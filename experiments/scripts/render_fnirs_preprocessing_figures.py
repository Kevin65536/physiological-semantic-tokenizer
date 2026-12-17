"""Illustrate the OMLC-only replay and all REFED reservation masks. No cache writes."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import tempfile

import fitz
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, patches
import mne
from mne.channels.layout import _find_topomap_coords
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist, pdist

from src.data.channel_geometry import records_from_refed_coordinates
from src.data.clean_physiology_cache import CleanPhysiologyCacheIndex
from src.data.fnirs_preprocessing_audit import corr, finish
from src.data.homer2_preprocessing import intensity_to_optical_density, modified_beer_lambert
from src.data.registry import REGISTERED_DATASETS
from src.data.unified_physiology import (
    load_cached_fnirs_record, load_native_fnirs_record, load_refed_reservations,
)

ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / 'experiments/runs/physiology_semantic_tokenizer/data_quality_audit/20261216_fnirs_preprocessing_pilot_v1/pilot'
EXAMPLES = [('subject_01', 'AF7Fp1', '前额'), ('subject_02', 'FC3C3', '左侧中央区'), ('subject_03', 'OzO1', '枕区')]


def examples():
    c = json.loads((PILOT/'resolved.json').read_text())['config']
    evidence = json.loads((PILOT/'subjects.json').read_text())
    records = CleanPhysiologyCacheIndex(ROOT/c['root']).records
    assert c['experiment_id'] == 'fnirs_preprocessing_pilot_v1'
    for sub, site, region in EXAMPLES:
        r, = [u for u in records if u.dataset_id == 'eeg_fnirs_single_trial'
              and u.canonical_subject_id == sub and u.record_id == 'session_00']
        audit, = [u['records'][0] for u in evidence if u['dataset']==r.dataset_id and u['subject']==sub]
        cached = load_cached_fnirs_record(ROOT, r)
        native = load_native_fnirs_record(ROOT, r)
        assert site+'_HbO' in audit['channels'] and audit['record']==r.record_id
        assert native['channel_names']==cached['channel_names'] and native['sample_rate_hz']==10
        ix = cached['channel_names'][::2].index(site+'_HbO')
        light = native['optical_intensity'][:,ix:ix+1,:]
        assert np.all(np.isfinite(light) & (light>0)) and cached['valid_mask'][:,ix].all()
        od, _ = intensity_to_optical_density(light)
        old, oldmeta = modified_beer_lambert(od,wavelengths_nm=(760.,850.))
        new, meta = modified_beer_lambert(od,wavelengths_nm=(760.,850.),
            source_detector_distance_cm=c['distance_cm'], partial_pathlength_factor=c['ppf'],
            extinction_coefficients=np.array(c['extinction']), coefficient_source=c['source'],
            extinction_unit='1/(M cm)', coefficient_log_base='10')
        # Independent base-10 forward check of the natural-log implementation.
        ref = np.median(light,axis=0)
        np.testing.assert_allclose(new @ np.array(c['extinction']).T*18e-6,
                                   -np.log10(light/ref),atol=1e-12)
        a,b = finish(old,10)[:,0],finish(new,10)[:,0]
        np.testing.assert_allclose(a,cached['values'][:,ix],rtol=1e-9,atol=1e-10)
        start = audit['start_sample']
        w = slice(start,start+500)
        assert start==(len(a)-500)//2
        vals = np.column_stack([np.arange(start,start+500)/10,light[w,0],od[w,0],new[w,0],a[w],b[w]])
        yield dict(subject=sub, site=site, region=region, join=r.join_key, reference_V=ref[0].tolist(),
                   n=len(a), start=start, old=oldmeta, omlc=meta, r=corr(a[w],b[w]).tolist(),
                   sd_old=a[w].std(0).tolist(), sd_new=b[w].std(0).tolist(),
                   replay_max_error=float(abs(a-cached['values'][:,ix]).max())), vals


def scalp():
    path = ROOT/REGISTERED_DATASETS['refed'].default_root/'fNIRS_coordinates.csv'
    rows = records_from_refed_coordinates(path)
    names = [r.channel_name for r in rows]
    assert names == [f'CH{i}' for i in range(1,52)]
    # Table 3: negative native x is right, negative y is anterior. Topomap uses RAS.
    xyz = np.array([[-r.x,-r.y,r.z] for r in rows])/1000
    assert (xyz[:17,0]>0).all() and (xyz[17:34,0]<0).all() and (xyz[34:,1]>0).all()
    info = mne.create_info(names, 10, 'eeg')
    info.set_montage(mne.channels.make_dig_montage(ch_pos=dict(zip(names,xyz)),coord_frame='head'))
    radius, center, _ = mne.bem.fit_sphere_to_headshape(info,dig_kinds='eeg',verbose=False)
    xy = _find_topomap_coords(info,np.arange(51),sphere=(*center,radius))-center[:2]
    xy *= .94 / np.linalg.norm(xy,axis=1).max()
    assert pdist(xy).min()>.106 and pdist(xy[34:]).min()>.12
    right, left = np.where(xyz[:,0]>.001)[0], np.where(xyz[:,0]<-.001)[0]
    mid = np.where(abs(xyz[:,0])<=.001)[0]
    d = cdist(xyz[right]*[-1,1,1],xyz[left])*1000
    i,j = linear_sum_assignment(d)
    assert (d[i,j]<3.2).all() and len(i)==24 and mid.tolist()==[37,42,47]
    assert np.array_equal(j,d.argmin(1)) and np.array_equal(i,d.argmin(0)[j])
    bits = np.stack([load_refed_reservations(ROOT,str(s)) for s in range(1,33)])
    assert bits.shape==(32,51)
    return rows, xy, bits, left[j], right[i], mid, d[i,j], np.r_[center,radius]


def extract(out):
    data=[]
    for n,(m,x) in enumerate(examples(),1):
        np.savetxt(out/f'wave_{n}.csv',x,delimiter=',',comments='',fmt='%.15g',
                   header='record_s,I760_V,I850_V,OD760_ln,OD850_ln,pre_HbO_uM,pre_HbR_uM,old_HbO_relative,old_HbR_relative,new_HbO_uM,new_HbR_uM')
        data.append(m)
    rows,xy,b,l,r,mid,d,sphere = scalp()
    with (out/'refed_channels.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['channel','source','detector','MNE_x_plot','MNE_y_plot','n_keep','n_drop','partner','mirror_error_mm']+[f'S{i:02}' for i in range(1,33)])
        match = {a:(b+1,e) for x,y,e in zip(l,r,d) for a,b in [(x,y),(y,x)]}
        for i,u in enumerate(rows):
            writer.writerow([i+1,u.source_index,u.detector_index,*xy[i],b[:,i].sum(),32-b[:,i].sum(),*match.get(i,('','')),*b[:,i]])
    paired = b[:,l]*b[:,r]
    ns = np.column_stack([b.sum(1),b[:,l].sum(1),b[:,r].sum(1),b[:,mid].sum(1),paired.sum(1),
                          b[:,l].sum(1)-paired.sum(1),b[:,r].sum(1)-paired.sum(1)])
    np.savetxt(out/'refed_subjects.csv',np.c_[np.arange(1,33),ns],fmt='%d',delimiter=',',comments='',
               header='subject,retained,left,right,midline,bilateral_pairs,left_only,right_only')
    info=dict(examples=data,mne=mne.__version__,sphere_m=sphere.tolist(),min_frontal_distance=float(pdist(xy[34:]).min()),
              left=(l+1).tolist(), right=(r+1).tolist(), midline=(mid+1).tolist(),
              config=str((PILOT/'resolved.json').relative_to(ROOT)))
    (out/'verification.json').write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n')

INK, MUTED, GRID = '#132f48', '#476077', '#dce5e8'
TEAL, BLUE, GOLD, ORANGE = '#00796f', '#2154a0', '#e9b144', '#bd4a27'
plt.rcParams.update({'font.family':['DejaVu Sans','Noto Sans CJK JP'], 'font.size':11,
                     'text.color':INK, 'axes.labelcolor':INK, 'axes.spines.top':False,
                     'axes.spines.right':False,'axes.spines.left':False, 'axes.edgecolor':GRID,
                     'xtick.color':MUTED,'ytick.color':MUTED,'xtick.major.size':0,'ytick.major.size':0,
                     'axes.unicode_minus':False,'mathtext.fontset':'stix','axes.axisbelow':True})


def canvas():
    return plt.figure(figsize=(12,6.6),facecolor='white')


def formula(fig, box, eq):
    """Render one complete expression in TeX and keep the formula source in the generator."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path/'eq.tex').write_text(r'''\documentclass[border=2pt]{standalone}
\usepackage{amsmath,xcolor}
\begin{document}\color[HTML]{132F48}$\displaystyle '''+eq+r'''$\end{document}''')
        subprocess.run(['pdflatex','-halt-on-error','-interaction=batchmode','eq.tex'],cwd=path,
                       check=True,stdout=subprocess.DEVNULL)
        subprocess.run(['pdftoppm','-r','480','-png','-singlefile','eq.pdf','eq'],cwd=path,check=True)
        ax = fig.add_axes(box)
        ax.imshow(plt.imread(path/'eq.png'))
        ax.axis('off')


def axes(fig, box, t, name, unit, color=INK):
    ax=fig.add_axes(box)
    ax.set_xlim(t[0],t[0]+50)
    ax.set_xticks(np.arange(335,385,10) if t[0]<=335 else np.arange(340,385,10))
    ax.grid(axis='y',color=GRID,linewidth=.7)
    ax.axhline(0,color='#8397a2',lw=.8)
    ax.set_title(name,loc='left',fontsize=12,pad=6,fontweight='bold',color=color)
    ax.set_ylabel(unit,fontsize=10)
    ax.tick_params(labelsize=9.5)
    return ax


def conversion(m,x):
    f=canvas()
    for y,k,title,eq in [
        (.939,'01','测得的电压如何变成光密度？',
         r'I_{0,\lambda}=\mathrm{median}_{t}\, I_{\lambda}(t),\qquad D_{\lambda}(t)=-\ln\frac{I_{\lambda}(t)}{I_{0,\lambda}},\qquad A_{\lambda}=\frac{D_{\lambda}}{\ln 10}'),
        (.631,'02','两种波长怎样分离两种色团？',
         r'E=\begin{bmatrix}586.00&1548.52\\1058.00&691.32\end{bmatrix},\qquad L=3\,\mathrm{cm}\times 6=18\,\mathrm{cm}'),
        (.321,'03','输出是相对参考点的浓度变化',
         r'\begin{bmatrix}\Delta\mathrm{HbO}\\\Delta\mathrm{HbR}\end{bmatrix}_{\!\mu\mathrm{M}}=\frac{10^6}{L}\,E^{-1}\begin{bmatrix}A_{760}\\A_{850}\end{bmatrix}')]:
        f.text(.012,y,k,weight='bold',fontsize=15,color=TEAL)
        f.text(.058,y,title,weight='bold',fontsize=14)
        formula(f,[.016,y-.146,.515,.112],eq)
    for y in [.885,.576,.264]:
        f.text(.562,y,'→',fontsize=23,color=TEAL,va='center')
    for y in [.709,.396]:
        f.add_artist(plt.Line2D([.012,.99],[y,y],transform=f.transFigure,color=GRID,lw=1))
    f.text(.014,.754,'每个波长各取整段记录的中位数。除以 ln 10 后与十进制消光系数相容。',fontsize=10.3)
    f.text(.014,.443,'行依次为 760、850 nm，列依次为 HbO、HbR。系数单位为 M⁻¹ cm⁻¹。',fontsize=10.3)
    f.text(.014,.112,'固定光程下解二元方程，乘以一百万将 mol/L 换算为 µmol/L。',fontsize=10.3)
    raw=x[250]
    f.text(.607,.94,f'实测例子    被试 01  /  AF7Fp1  /  {raw[0]:.1f} s',fontsize=13,color=BLUE,weight='bold')
    for j,tag in enumerate(['760 nm','850 nm']):
        y=.855-.070*j
        f.text(.608,y,tag,fontsize=12,weight='bold')
        f.text(.714,y,f'{raw[1+j]:.6f} V    参考 {m["reference_V"][j]:.6f} V',fontsize=11.5)
        f.text(.61,.625-.073*j,tag,fontsize=12,weight='bold')
        f.text(.71,.625-.073*j,f'D = {raw[3+j]:+.6f}     A = {raw[3+j]/np.log(10):+.6f}',fontsize=11)
    f.text(.608,.468,'源探间距 3 cm，假设光程因子为 6。',fontsize=11)
    f.text(.608,.32,'滤波前  /  µM',weight='bold',fontsize=12)
    f.text(.608,.245,f'HbO   {raw[5]:+.5f}       HbR   {raw[6]:+.5f}',weight='bold',fontsize=14,color=TEAL)
    f.text(.608,.165,'整段带通滤波后  /  µM',weight='bold',fontsize=12)
    f.text(.608,.09,f'HbO   {raw[9]:+.5f}       HbR   {raw[10]:+.5f}',weight='bold',fontsize=14,color=TEAL)
    return f


def z(a):
    return (a-a.mean(0))/a.std(0)


def steps(x):
    f=canvas()
    t=x[:,0]
    for j, wave in enumerate([760,850]):
        for i, (what,unit,color) in enumerate([('光强电压','V',BLUE),
                                                ('自然对数光密度','无量纲',ORANGE),
                                                ('浓度变化','µM',TEAL)]):
            tag=f'{wave} nm' if i<2 else ('HbO','HbR')[j]
            ax=axes(f,[.09+.493*j,.715-.301*i,.398,.188],t,
                    f'{i+1:02}    {tag}     {what}',unit,color)
            v=x[:,1+2*i+j]
            ax.plot(t,v,color=color,lw=1 if i!=2 else .75,alpha=.96 if i!=2 else .65)
            if i==2:
                ax.plot(t,x[:,9+j],color=INK,lw=1.9)
            ax.axvline(t[250],color=MUTED,ls='--',lw=1)
            ax.plot(t[250],v[250],'o',mec='white',mew=.7,ms=5.6,color=color)
            traces = np.column_stack([v,x[:,9+j]]) if i==2 else v
            amp=np.ptp(traces)
            ax.set_ylim(traces.min()-.1*amp,traces.max()+.1*amp)
            ax.ticklabel_format(useOffset=False)
    f.text(.5,.018,'记录时间（秒）      虚线与圆点定位上一页的 359.6 秒。底行的绿色细线为滤波前信号，深蓝粗线为滤波后信号。',ha='center',fontsize=10.5)
    return f


def summary_waves(ex):
    f=canvas()
    for i,(m,x) in enumerate(ex):
        for j,tag in enumerate(['HbO','HbR']):
            t=x[:,0]
            ax=axes(f,[.078+.496*j,.706-.304*i,.407,.205],t,
                    f"{i+1:02}   {m['site']}   ·   {tag}     r = {m['r'][j]:.5f}",'SD')
            ax.plot(t,z(x[:,9+j]),color=TEAL,lw=2.5)
            ax.plot(t,z(x[:,7+j]),'--',color=ORANGE,lw=1.35,dashes=(3.5,2.7))
            ax.set_ylim(-3.65,3.65)
            ax.set_yticks([-3,0,3])
    f.text(.5,.015,'记录时间（秒）      每行是一名被试的中央 50 秒，横轴为该记录内的实际时间。',ha='center',fontsize=11)
    return f


def comparison(m,x):
    f=canvas()
    t=x[:,0]
    for j,h in enumerate(['HbO','HbR']):
        a,b=x[:,7+j],x[:,9+j]
        for i,(trace,method,unit,color) in enumerate([(a,'原系数','相对单位',ORANGE),(b,'OMLC','µM',TEAL)]):
            ax=axes(f,[.084+.493*j,.719-.298*i,.405,.184],t,
                    f'{h}   /   {method}      SD = {trace.std():.5f}',unit,color)
            ax.plot(t,trace,color=color,lw=1.6)
            ax.set_ylim((-1 if i else -.01)*(.78 if j==0 else .32),
                        (1 if i else .01)*(.78 if j==0 else .32))
            ax.set_yticks(np.array([-1,0,1])*(.6 if j==0 else .25)*(1 if i else .01))
        dist=z(b)-z(a)
        ax=axes(f,[.084+.493*j,.12,.405,.178],t,
                f'{h}   /   标准化后之差      r = {m["r"][j]:.5f}','SD',BLUE)
        ax.fill_between(t,dist,0,color='#d4e3fa')
        ax.plot(t,dist,color=BLUE,lw=1.4)
        ax.set_ylim(-.32,.32)
        ax.set_yticks([-.25,0,.25])
        p=int(np.argmax(abs(dist)))
        ax.plot(t[p],dist[p],'o',color=BLUE,ms=5)
    f.text(.5,.015,'记录时间（秒）     同色团各页使用相同的纵轴范围。蓝点标出窗内绝对差最大的位置。',ha='center',fontsize=11)
    return f


def head(ax,xy,values,mode):
    ax.set_aspect('equal')
    ax.set(xlim=(-1.135,1.135),ylim=(-1.025,1.155))
    ax.axis('off')
    for side in (-1,1):
        ax.add_patch(patches.Ellipse((side*.994,0),.123,.32,facecolor='#f6f9fb',ec=MUTED,lw=1.25))
        ax.text(side*.76,.49,'左' if side<0 else '右',ha='center',weight='bold',fontsize=12)
    ax.plot([-.11,0,.11],[.987,1.119,.987],lw=1.3,color=MUTED)
    ax.add_patch(patches.Circle((0,0),1,fc='#f6f9fb',ec=MUTED,lw=1.35,zorder=2))
    ax.plot([0,0],[-.97,.99],ls=(0,(3,4)),color='#b2c4ce',lw=.8,zorder=2.1)
    for i,((a,b),v) in enumerate(zip(xy,values),1):
        marker='o'
        if mode=='count':
            color=colors.to_hex(CMAP(v/32))
            fg='white' if v>=23 else INK
        elif mode=='type':
            color,marker,fg = (TEAL,'o','white') if v==32 else ((ORANGE,'s','white') if v==0 else (GOLD,'o',INK))
        else:
            color,marker,fg = (TEAL,'o','white') if v else (ORANGE,'s','white')
        ax.scatter(a,b,s=281 if marker=='o' else 214,marker=marker,c=color,edgecolors='white',lw=.7,zorder=3)
        ax.text(a,b,str(int(v) if mode=='count' else i),ha='center',va='center',
                weight='bold',color=fg,fontsize=8.4,zorder=4)
    ax.text(0,-.44,'前额区在上',color=MUTED,ha='center',fontsize=10.5)
    ax.text(0,-.54,'鼻尖 ↑',color=MUTED,ha='center',fontsize=10)


CMAP=colors.LinearSegmentedColormap.from_list('retention',['#f9dfc4','#f5d8ac','#8fd1c3','#287c80','#064b56'])


def heads(xy,b,subjects=None):
    f=canvas()
    for j in range(2):
        ax=f.add_axes([.005+j*.495,.085,.495,.855])
        if subjects is None:
            title=['通道编号   /   标记是否一致','保留人数   /   分母 32 人'][j]
            head(ax,xy,b.sum(0),['type','count'][j])
        else:
            n=subjects[j]
            title=f'被试 {n:02}     保留 {b[n-1].sum()}    剔除 {51-b[n-1].sum()}'
            head(ax,xy,b[n-1],'bits')
        f.text(.252+j*.495,.951,title,ha='center',color=INK,weight='bold',fontsize=14)
    if subjects is None:
        for pos,color,sym,txt in [(.021,TEAL,'●','全为 1'),(.158,GOLD,'●','随人变化'),(.322,ORANGE,'■','全为 0')]:
            f.text(pos,.034,sym,fontsize=15,color=color,va='center')
            f.text(pos+.026,.034,txt,fontsize=11,va='center')
        ax=f.add_axes([.576,.063,.345,.014])
        cb=f.colorbar(matplotlib.cm.ScalarMappable(norm=colors.Normalize(0,32),cmap=CMAP),cax=ax,
                      orientation='horizontal',ticks=[0,8,16,24,32])
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=9)
    else:
        for pos,color,sym,txt in [(.188,TEAL,'●','标记 1，保留'),(.429,ORANGE,'■','标记 0，剔除')]:
            f.text(pos,.045,sym,fontsize=15,color=color,va='center')
            f.text(pos+.026,.045,txt,fontsize=11,va='center')
        f.text(.67,.045,'图中数字为 CH 编号',va='center',fontsize=11)
    return f


def bilateral(b,left,right):
    f=canvas()
    for j,side in enumerate([left,right]):
        ax=f.add_axes([.085+.468*j,.069,.39,.84])
        y=np.arange(24)
        both=(b[:,left]*b[:,right]).sum(0)
        cnt=b[:,side].sum(0)
        ax.barh(y,cnt,color=GOLD,height=.69)
        ax.barh(y,both,color=TEAL,height=.69)
        ax.set_yticks(y,[f'CH{idx+1:02}' for idx in side],fontsize=9.5)
        for k,n in enumerate(cnt):
            ax.text(n+.5,k,str(n),va='center',fontsize=9.6)
        ax.axhline(16.5,color=INK,lw=1)
        ax.set(xlim=(0,35),ylim=(23.6,-.6),xticks=[0,8,16,24,32])
        ax.grid(axis='x',color=GRID)
        ax.set_title(('左侧   /   保留 715 次','右侧   /   保留 607 次')[j],fontsize=13,pad=9,weight='bold')
    f.text(.5,.003,'保留人数      绿色为双侧都有的被试，黄色为仅本侧有的被试。上方 17 对为颞区，下方 7 对为额区。',ha='center',fontsize=10.5)
    return f


def bitgrid(bits):
    f=canvas()
    ax=f.add_axes([.05,.085,.9,.835])
    ax.pcolormesh(bits,cmap=colors.ListedColormap([ORANGE,TEAL]),vmin=0,vmax=1,
                  linewidth=.36,edgecolors='white',antialiased=True)
    ax.invert_yaxis()
    ax.set_xticks(np.arange(51)+.5,range(1,52),fontsize=8.2)
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(32)+.5,[f'{s:02}' for s in range(1,33)],fontsize=8.3)
    for i,j in zip(*np.where(bits==0)):
        ax.text(j+.5,i+.5,'×',va='center',ha='center',color='white',fontsize=8.5,weight='bold')
    for i,s in enumerate(bits.sum(1)):
        ax.text(51.35,i+.5,str(s),fontsize=8.5,va='center')
    for x in [17,34]:
        ax.axvline(x,color='white',lw=2.5)
    for i,title in enumerate(['右颞区  01–17','左颞区  18–34','额区  35–51']):
        f.text(.20+.3*i,.969,title,ha='center',fontsize=12.5,weight='bold')
    f.text(.5,.015,'每行为一名被试，顶部为通道编号，右侧为保留数。绿色表示 1，橙色带叉表示 0。',ha='center',fontsize=11)
    return f


def pages(out):
    v=json.loads((out/'verification.json').read_text())
    ex=[(m,np.loadtxt(out/f'wave_{i}.csv',delimiter=',',skiprows=1))
        for i,m in enumerate(v['examples'],1)]
    raw=np.genfromtxt(out/'refed_channels.csv',delimiter=',',skip_header=1)
    b=raw[:,9:].T.astype(int)
    xy=raw[:,3:5]
    l,r=np.array(v['left'])-1,np.array(v['right'])-1
    assert b.shape==(32,51) and b.sum()==1409 and (b[:,l].sum(),b[:,r].sum())==(715,607)
    assert ((b[:,l]*b[:,r]).sum()==579 and (b.sum(0)==32).sum()==12 and (b.sum(0)==0).sum()==1)
    source='Single-Trial   /   NIRS cnt.mat   ·   session 00    /    OMLC · Prahl    /    fnirs preprocessing pilot v1'
    source2='REFED   /   fNIRS coordinates.csv  ·  fNIRS reservations.csv   /   Ning 等，表 3    /    MNE '+v['mne']
    yield ('01_method','SINGLE-TRIAL     /     计算过程','两路光强怎样换算成 HbO 和 HbR 的浓度变化？',
           '同一源探对同步记录 760 和 850 nm 的探测器电压。用修正 Beer–Lambert 定律（MBLL），逐时刻求解两种色团的变化。',
           conversion(*ex[0]),'浓度变化的参考来自该记录各波长的光强中位数。HbO 是氧合血红蛋白，HbR 是脱氧血红蛋白。'
           '右下方的滤波结果使用整段记录，经三阶 Butterworth 双向带通（0.01–0.2 Hz）得到，单个采样点无法独立算出滤波值。',source)
    yield ('02_steps','SINGLE-TRIAL     /     逐步读图','从两条电压曲线到两种血红蛋白的浓度变化',
           '第 1、2 行按波长分列，光强升高时光密度下降。第 3 行按色团分列，每条浓度曲线都由两路光密度共同计算。',
           steps(ex[0][1]),'被试 01 的 AF7Fp1 通道。各图纵轴按本图的量和范围标注。整段滤波抑制慢漂移和高频变化。'
           '在 359.6 秒，HbR 从滤波前的 −0.134 µM 变为滤波后的 +0.020 µM。符号变化来自滤波，跨方法比较时保持滤波完全相同。',source)
    yield ('03_overlay','SINGLE-TRIAL     /     三组实测波形','同一色团跨方法对比，枕区 HbR 的差异最大',
           '绿色实线为 OMLC，橙色虚线为原方法。分别减去各自窗内均值、除以窗内标准差（SD），只比较形状。r 为同一色团的 Pearson 相关。',
           summary_waves(ex),'首批被试 01–03 各取首段中央 50 秒（10 Hz，500 点）。原系数两行分别为 (0.148, 0.384)、(0.252, 0.179)，输出为相对量。'
           '仅更换系数及单位和对数换算，未做运动校正。三例的被试与位置同时不同。',source)
    for i,(m,x) in enumerate(ex,1):
        a,both=x[:,7:9],x[:,9:11]
        diff=z(both)-z(a)
        pt=abs(diff[:,1]).argmax()
        caption=(f'第 1、2 行使用各方法原生单位，纵轴独立缩放。第 3 行为 OMLC 减原方法的标准化差值。'
                 f'在 {x[pt,0]:.1f} 秒，HbR 差值为 {diff[pt,1]:+.3f} SD，窗内绝对差最大。'
                 f'图中 r 衡量同色团波形的一致性，不能用于判断浓度估计的准确度。')
        yield (f'0{i+3}_site_{i}',f'SINGLE-TRIAL     /     实例 0{i}',f'被试 0{i}    ·    {m["region"]}    /    {m["site"]}',
               f'原记录 {x[0,0]:.1f} 至 {x[0,0]+50:.1f} 秒，右端点不计。两种方法均用整段记录滤波后截窗。SD 在本窗口内计算。',
               comparison(m,x),caption,source)
    yield ('07_retention','REFED     /     全部 32 名被试','51 个位置中，38 个位置的标记随被试变化',
           '按每人自己的标记筛选。左图读通道编号，右图在同一位置读保留人数。图顶为鼻尖，图左为被试左侧，点表示源探对的测量位置。',
           heads(xy,b),'12 个位置全为 1，只有 CH10 全为 0。共用 T11 光源的 CH10、CH12、CH15 分别保留 0、1、1 人。'
           '先将原坐标 X、Y 取反并保留 Z，以 MNE 拟合头球并投影，所有点等比缩放。坐标为群体布局，未手动移动额区点。',source2)
    yield ('08_masks','REFED     /     被试与通道','同一编号在不同被试中分别取 0 或 1',
           '共 1,632 个被试与通道组合，其中 1,409 个标记为 1。每人保留 35–49 个位置。一行标记在同一被试的各视频间共用。',
           bitgrid(b),'保留固定的 51 个通道身份，用每人自己的掩码标识可用位置。标记 0 时同时剔除该位置的 HbO 和 HbR。'
           '若标记 1 的某段信号仍为恒定或缺失，也应排除该段。跨人统计逐位置报告有效人数，避免以多数票覆盖个人记录。',source2)
    yield ('09_pairs','REFED     /     左右覆盖','31 人左侧保留更多，1 人两侧数量相等',
           '先在三维空间将右侧位置镜像，以总距离最小做一对一配对。24 对的镜像偏差为 0.35–3.16 mm。中线 CH38、43、48 单列。',
           bilateral(b,l,r),'左右比较限于同一人两侧均可用的对应位置，合计 579 对。另有 136 个仅左侧、28 个仅右侧保留，中线保留 87 次。'
           '一般分析可保留单侧有效数据。比较半球时先按被试求配对差，再跨人汇总，不用对侧信号填补。',source2)
    for j in range(16):
        ids=(2*j+1,2*j+2)
        notes=[]
        for n in ids:
            row=b[n-1]
            notes.append(f'被试 {n:02}    左 {row[l].sum()}，右 {row[r].sum()}，中线 {row[np.array(v["midline"])-1].sum()}，两侧齐全 {sum(row[l]*row[r])} 对。')
        yield (f'{10+j:02}_subjects_{ids[0]:02}_{ids[1]:02}','REFED     /     逐被试头皮图',
               f'被试 {ids[0]:02} 与 {ids[1]:02} 的通道标记',
               '绿圆点表示标记 1，橙方块表示标记 0。数字是通道编号。各页采用相同的 MNE 投影，左侧对应被试左半球。',
               heads(xy,b,ids),'      '.join(notes)+'\n此处只统计 reservations 标记。若需分析每段信号，还要与该段实测有效性取交集。',source2)


TEX = r'''\documentclass{article}
\usepackage[paperwidth=13in,paperheight=9.7in,left=.5in,right=.5in,top=.30in,bottom=.18in]{geometry}
\usepackage{xeCJK,graphicx,xcolor}
\setmainfont{DejaVu Sans}
\setCJKmainfont{Noto Sans CJK SC}[BoldFont=Noto Sans CJK SC Bold]
\definecolor{ink}{HTML}{132F48}\definecolor{muted}{HTML}{476077}\definecolor{teal}{HTML}{00796F}
\pagestyle{empty}\parindent0pt\setlength{\parskip}{0pt}
\newcommand{\pg}[7]{\noindent
{\color{teal}\bfseries\fontsize{11}{13}\selectfont #1\hfill #2}\par\vspace{7pt}
{\color{ink}\bfseries\fontsize{23}{27}\selectfont #3\par}\vspace{6pt}
{\color{muted}\fontsize{12}{16}\selectfont #4\par}\vspace{6pt}
\includegraphics[width=12in]{#5}\par\vspace{5pt}
{\color{ink}\fontsize{12}{17}\selectfont #6\par}\vfill
{\color{muted}\fontsize{9}{11}\selectfont #7\hfill fNIRS    /    2026-12-17}\par\newpage}
\begin{document}
'''


def render(out):
    body = [TEX]
    for i,(name,section,title,caption,f,explain,source) in enumerate(pages(out),1):
        if i in range(2,7):
            for ax in f.axes:
                lo,hi=ax.get_ylim()
                for line in ax.lines:
                    if len(line.get_ydata()) >= 500:
                        assert lo < min(line.get_ydata()) and hi > max(line.get_ydata()), name
        f.savefig(out/(name+'.png'),dpi=240,facecolor='white')
        plt.close(f)
        args=[section,f'{i:02}   /   25',title,caption,name+'.png',explain.replace('\n',r'\par '),source]
        body.append(r'\pg'+''.join('{'+arg+'}' for arg in args))
    (out/'figures.tex').write_text('\n'.join(body)+r'\end{document}')
    subprocess.run(['xelatex','-halt-on-error','-interaction=nonstopmode','figures.tex'],cwd=out,
                   stdout=subprocess.DEVNULL,check=True)
    with fitz.open(out/'figures.pdf') as doc:
        assert len(doc)==25
        for page in doc:
            assert len(page.get_images())==1 and len(page.get_text())>130
            image=page.get_images()[0]
            assert image[2:4]==(2880,1584)
            if page.number in [0,1,2,6,7,8,9]:
                page.get_pixmap(matrix=fitz.Matrix(2,2)).save(out/f'preview_{page.number+1:02}.png')
        for start,stop,filename in [(0,5,'Single-Trial_OMLC'),(6,24,'REFED_MNE')]:
            with fitz.open() as section:
                section.insert_pdf(doc,from_page=start,to_page=stop)
                section.save(out/(filename+'.pdf'),garbage=4,deflate=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    extract(args.out)
    render(args.out)
