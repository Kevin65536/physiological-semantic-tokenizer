"""Render physiological word members, observed partner patterns and native-space dictionaries."""
import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr

from render_full_qc_codebook_tsne import BANDS, K, load_books, read, supported
from retrain_joint_qc_tokenizer import OUT

EVALUATION = OUT / 'evaluation'
ATLAS = EVALUATION / 'physiology_tsne_v1'
MEMBERS = EVALUATION / 'codebrain_figure4_v1'
COLORS = ['#007568', '#a34d26']


def word_neighbors(out, words, neighbors):
    """Follow the illustrated EEG and Hb words to their first five geometric neighbors."""
    singles = read(MEMBERS / 'summary.json')['singles']
    hb_words = [x for x in read(ATLAS / 'selected_members.json') if x['book'] == 'hb_S']
    anchors = [(words.loc[(words.modality == 'eeg') & (words.branch == s['branch']) &
                          (words.id == s['ID']), 'book'].item(), s['ID']) for s in singles]
    anchors.extend((item['book'], item['id']) for item in hb_words)
    fig, axes = plt.subplots(2, 2, figsize=(11.3, 6.2), sharex='row')
    fig.subplots_adjust(left=.15, right=.96, top=.82, bottom=.15, wspace=.48, hspace=.55)
    fig.suptitle('从真实片段出发，查这个词在码本里最近的五个邻居', fontsize=17)
    for ax, (book, anchor) in zip(axes.flat, anchors, strict=True):
        near = neighbors[(neighbors.book == book) & (neighbors.id == anchor)].head(5)
        ids = [anchor, *near.neighbor_id.tolist()]
        fr = words[words.book == book].set_index('id').loc[ids]
        eeg = book.startswith('eeg')
        field = 'X_alpha_pct' if eeg else 'X_hbo_slope'
        ok = supported(fr, field, 'train') & supported(fr, field, 'validation')
        for j, (_, row) in enumerate(fr.iterrows()):
            if ok.iloc[j]:
                a, b = row['train_' + field], row['validation_' + field]
                ax.plot([a, b], [j, j], c='#8c9598', lw=1)
                ax.scatter(a, j, marker='o', facecolors='white', edgecolors=COLORS[0], zorder=3)
                ax.scatter(b, j, marker='s', color=COLORS[1], zorder=3, s=24)
            else:
                ax.text(.02, j, '支持不足', transform=ax.get_yaxis_transform(), va='center', fontsize=9)
        labels = [f'原词  {anchor}'] + [f'{int(r.neighbor_id)}   ·   {r.distance:.2f}' for r in near.itertuples()]
        ax.set_yticks(range(6), labels)
        ax.set_ylim(5.5, -.5)
        ax.grid(axis='x', alpha=.15)
        ax.set_title(book.replace('eeg_', 'EEG-').replace('hb_', 'Hb-') + f'    |    ID {anchor}', loc='left', fontsize=11)
        ax.set_xlabel('实测 α 占比（%）' if eeg else '实测 HbO 斜率（训练 SD/s）', fontsize=10)
    fig.text(.06,.035,'空心圆为训练被试均值，实心方块为开发被试均值。行标签为 ID 与原空间距离；近邻按全部中心确定，属性支持不足的词保留原位。',fontsize=10)
    fig.savefig(out/'word_neighbors.png', dpi=220)
    plt.close(fig)


def structure_page(out, book, frame, distances, order, gaps, ratio, rho, total):
    """Both matrices use the same leaf order. Reduce blocks by their arithmetic mean."""
    name, modality, branch, stage, role, _, _ = book
    starts = np.linspace(0, len(order), min(200, len(order)) + 1, dtype=int)
    counts = np.diff(starts)
    label = f'Hb-{branch}'
    if modality == 'eeg':
        label = f'EEG-{branch} · {BANDS[role]} Hz · ' + ('导引' if stage == 'pilot' else '残差')
    feature = 'α 占比差（百分点）' if modality == 'eeg' else 'HbO 斜率差（训练 SD/s）'
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), gridspec_kw={'width_ratios': [1, 1, .95]})
    fig.subplots_adjust(left=.055, right=.975, bottom=.22, top=.78, wspace=.47)
    fig.suptitle(f'{label}    |    向量相近的词，实测成员也相似吗？', x=.04, ha='left', fontsize=17)
    for ax, values, title, unit in zip(axes[:2], [distances, gaps],
                                      ['赋码向量的距离', '同一顺序的实测属性差'], ['欧氏距离', feature]):
        matrix = squareform(values)[np.ix_(order, order)]
        blocks = np.add.reduceat(np.add.reduceat(matrix, starts[:-1], axis=0), starts[:-1], axis=1)
        means = blocks / np.outer(counts, counts)
        im = ax.imshow(means, origin='lower', cmap='magma_r', interpolation='nearest',
                       extent=(0, len(means), 0, len(means)))
        fig.colorbar(im, ax=ax, fraction=.046, pad=.035).ax.tick_params(labelsize=8)
        ax.set(title=title, xlabel=f'聚类顺序（{len(means)} 组）', ylabel='同序词组')
        ax.set_title(f'{title}\n{unit}', fontsize=11)

    # Sort only by encoder distance; equal-sized bins include every distinct pair once.
    bins = np.array_split(np.argsort(distances, kind='stable'), 5)
    axes[2].plot(range(1, 6), [gaps[i].mean() for i in bins], 'o-', color=COLORS[0])
    axes[2].axhline(gaps.mean(), color='#666666', ls='--', label='同库所有不同词对')
    axes[2].set(xlabel='向量距离五等份（近 → 远）', ylabel=feature, xticks=range(1, 6))
    axes[2].set_title('开发成员差异随距离的变化', fontsize=11)
    axes[2].legend(frameon=False, fontsize=9)
    fig.text(.05, .068, f'支持词 {len(frame):,}/{total:,}    ·    每词 10 近邻 / 全词对属性差 {ratio:.3f}'
             f'    ·    同词训练与开发属性秩相关 {rho:.3f}    ·    距离及色标仅在本页内可比', fontsize=10)
    fig.savefig(out / f'{name}.png', dpi=210)
    plt.close(fig)


def structure(out):
    words = pd.read_csv(ATLAS / 'word_map.csv.gz')
    checks = pd.read_csv(ATLAS / 'attribute_checks.csv').set_index(['book', 'attribute'])
    methods = read(ATLAS / 'methods.json')
    bundle = read(OUT / 'bundle.json')
    if read(MEMBERS / 'summary.json')['bundle'] != methods['bundle']:
        raise ValueError('Displayed members and codebook atlas refer to different bundles')
    if methods['hashes'] != {mod: bundle[mod]['sha256'] for mod in ('eeg', 'hb')}:
        raise ValueError('Attribute atlas and assignment vectors refer to different models')
    orders, neighbors, records = [], [], []
    for book in load_books():
        name, mod, _, _, _, offset, vectors = book
        fr = words[words.book == name].sort_values('id')
        ids = fr.id.to_numpy()
        np.testing.assert_array_equal(ids, offset + np.arange(len(vectors)))
        # All centres are searchable, even if no observed phenotype can be assigned.
        all_dist = squareform(pdist(vectors))
        np.fill_diagonal(all_dist, np.inf)
        near = np.argsort(all_dist, axis=1, kind='stable')[:, :K]
        neighbors.append(pd.DataFrame(dict(book=name, id=np.repeat(ids, K),
            rank=np.tile(np.arange(1, K+1), len(ids)), neighbor_id=ids[near].ravel(),
            distance=np.take_along_axis(all_dist, near, axis=1).ravel())))
        field = 'X_alpha_pct' if mod == 'eeg' else 'X_hbo_slope'
        keep = (supported(fr, field, 'train') & supported(fr, field, 'validation')).to_numpy()
        sub = fr[keep]
        if len(sub) <= K:
            raise ValueError(f'{name} has insufficient support for its registered neighbor comparison')
        dmat = all_dist[np.ix_(keep, keep)]
        nearest = np.argsort(dmat, axis=1, kind='stable')[:, :K]
        dist = squareform(dmat, checks=False)
        order = leaves_list(linkage(dist, method='average'))
        values = sub['validation_' + field].to_numpy()
        gaps = pdist(values[:, None], metric='cityblock')
        ratio = np.abs(values[:, None] - values[nearest]).mean() / gaps.mean()
        rho = spearmanr(sub['train_' + field], values).statistic
        ref = checks.loc[name, field]
        np.testing.assert_allclose([len(values), ratio, rho], [ref.n, ref.neighbor_random_ratio,
                                                              ref.train_dev_spearman], rtol=1e-6)
        order_frame = sub.iloc[order][['book', 'id', 'train_' + field, 'validation_' + field]].copy()
        order_frame.columns = ['book', 'id', 'train_value', 'development_value']
        order_frame['attribute'] = field
        order_frame['order'] = np.arange(len(order))
        starts = np.linspace(0, len(order), min(200, len(order)) + 1, dtype=int)
        order_frame['display_group'] = np.repeat(np.arange(len(starts)-1), np.diff(starts))
        orders.append(order_frame)
        records.append(dict(book=name, attribute=field, eligible=len(sub), total=len(ids),
                            near_to_all=ratio, train_dev_rho=rho))
        structure_page(out, book, sub, dist, order, gaps, ratio, rho, len(ids))
    neighbor_table = pd.concat(neighbors, ignore_index=True)
    neighbor_table.to_csv(out / 'neighbors.csv.gz', index=False)
    word_neighbors(out, words, neighbor_table)
    pd.concat(orders).to_csv(out / 'matrix_order.csv.gz', index=False)
    summary = pd.DataFrame(records)
    summary.to_csv(out / 'structure.csv', index=False)
    return summary


def partner_page(out):
    pairs = pd.read_csv(MEMBERS / 'partner_span.csv')
    np.testing.assert_array_equal(pairs.dev_alpha.notna(), pairs.dev_n > 0)
    if (pairs.train_n < 4).any() or (pairs.train_people < 2).any():
        raise ValueError('Training partner support differs from the retained selection')
    keys = ['fixed', 'site', 'anchor']
    data = pairs.pivot(index=keys, columns='order', values=['train_alpha', 'dev_alpha', 'dev_people'])
    if set(data.train_alpha.columns) != {0, 1, 2} or data.train_alpha.isna().any().any():
        raise ValueError('Each training anchor requires three ordered partners')
    stats = pd.DataFrame(index=data.index)
    stats['train_span_pp'] = data.train_alpha[2] - data.train_alpha[0]
    stats['dev_signed_span_pp'] = data.dev_alpha[2] - data.dev_alpha[0]
    stats['min_dev_people'] = data.dev_people.min(axis=1)
    stats['complete'] = data.dev_alpha.notna().all(axis=1)
    stats['ordered'] = ((data.dev_alpha[0] < data.dev_alpha[1]) &
                        (data.dev_alpha[1] < data.dev_alpha[2])).where(stats.complete)
    stats.to_csv(out / 'partner_recurrence.csv')
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.7), sharex=True, sharey=True)
    fig.subplots_adjust(left=.09, right=.96, top=.76, bottom=.22, wspace=.14)
    fig.suptitle('固定同一电极上的一个词，搭档间的 α 差异能否复现？', fontsize=16)
    descriptions = []
    for ax, fixed, color in zip(axes, 'SO', COLORS):
        part = stats.loc[fixed]
        complete = part[part.complete]
        strong = complete.min_dev_people >= 2
        for use, marker, label in [(strong, 'o', '每个词对均 ≥2 人'), (~strong, 'x', '至少一个词对仅 1 人')]:
            ax.scatter(complete.loc[use, 'train_span_pp'], complete.loc[use, 'dev_signed_span_pp'],
                       marker=marker, color=color, s=28, label=label)
        ax.axhline(0, color='#666', ls='--', lw=.9)
        ax.axline((0, 0), slope=1, color='#999', ls=':', lw=.9)
        ax.set_title(f'固定 {fixed} 词   ·   三个搭档均复现 {len(complete)}/{len(part)} 组')
        ax.set_xlabel('训练中高、低搭档的 α 占比差（百分点）')
        observed = complete[strong]
        descriptions.append(f'固定 {fixed}：{len(complete)}/{len(part)} 组在开发中找齐三个搭档；'
                            f'{len(observed)} 组的每个搭档均有至少两人，其中 '
                            f'{(observed.dev_signed_span_pp > 0).sum()} 组高低方向复现，'
                            f'{int(observed.ordered.sum())} 组完整保留低、中、高次序。')
    axes[0].set_ylabel('开发中同两个搭档的有符号 α 差（百分点）')
    axes[0].legend(frameon=False, fontsize=9)
    fig.text(.09,.055,'每点为 Simultaneous 的一个电极与固定词组合；虚线为方向翻转界线，点线为训练与开发差值相等。',fontsize=10)
    fig.savefig(out/'partner_recurrence.png', dpi=220)
    plt.close(fig)
    return ' '.join(descriptions)


def report(out, summary, partner_text):
    from playwright.sync_api import sync_playwright
    def relative(p):
        return os.path.relpath(p, out)
    def page(title, image, caption):
        path = relative(image)
        return f'<section><h2>{title}</h2><img src="{path}" alt="{title}"><p>{caption}</p></section>'
    pages = [
        page('同词成员与自然出现的 EEG 词对', MEMBERS/'figure4.png',
             '从 2,619 个符合训练支持的候选中按跨人波形一致性或 α 占比选词。上排细线为不同开发被试的真实两秒观测，粗线为被试等权均值，色带为成员逐点 P10–P90。'
             '下排固定电极和 S 或 O，展示训练中反复出现的三个搭档。每列上图是一片实测波形，下图是该组合的被试等权平均频谱。两方向共有五种不同配对。'),
        page('EEG 的谱形与 Hb 两个色团的变化方向', ATLAS/'observed_examples.png',
             '同库内按训练属性接近 P20/P80 选词。Hb-S 121 和 99 的开发 HbO 斜率分别为 −0.245 和 +0.229 个训练 SD/s；HbR 沿用同一 ID。'
             '实线为被试等权实测均值，色带为全部片段 P10–P90。Hb 两秒轨迹去片内均值，保留升降方向。'),
        page('逐个核对训练中找到的 EEG 搭档', out/'partner_recurrence.png',
             '同电极固定一个词，以训练成员的实测 α 占比选低、中、高三个搭档；各词对至少 4 个训练片段、2 名训练被试。'
             '先在人内平均再跨人等权。' + partner_text + ' 各组可共享人、电极或词对；计数是描述性复现。'),
        page('从成员图定位到相邻码字', out/'word_neighbors.png',
             'EEG 以训练阶段选定的两例为锚点，Hb 以训练 HbO 斜率的 P20/P80 例词为锚点。'
             '原词和邻居的属性均由各自实际成员计算，同一行的两个标记分别来自训练与开发人群。'
             'EEG 图的属性为 α 功率占比；S 971 的片内时域模板见首页。'),
    ]
    slides = ['eeg_S_pilot_0', 'eeg_O_pilot_3', 'hb_S', 'hb_O']
    for book in slides:
        pages.append(page('码本内部结构 · '+book, out/(book+'.png'),
            '左图用本子库赋码中心的原始欧氏距离作平均连接层次聚类；中图按完全相同的顺序画开发被试的实测属性绝对差。'
            '两轴同序，最多分成 200 组，每格为组间词对均值。右图按距离将全部不同词对等分五组，虚线是全库支持词对均值。'
            '10 近邻在有支持的词中逐词等权；其比值低于 1 表示邻居的成员属性更相近。'))
    links = '　'.join(f'<a href="{book}.png">{book}</a>' for book in summary.book)
    methods = ('每个词的属性先取人内片段均值，再跨人等权；每个划分均须至少 8 个有限片段和 2 名被试。'
               '训练 60 人，普通开发 16 人。EEG 取去均值 Hann 谱 [8,13) Hz 占 [1,45] Hz 功率的百分比；'
               'HbO 取 20 个 10 Hz 样点拟合的线性斜率。缺测及静默专用 ID 没有普通中心。'
               'EEG 每个分支、阶段及编码频带各有独立坐标；角色频带与实测片段的主频分别标注。'
               '矩阵灰度或簇块的大小取决于排序，判断依据是原空间近邻属性差及其跨人群复现。'
               '即使同词排序可复现，不同词也可能来自不同被试、测点或幅度条件。')
    sources = f'<a href="{relative(MEMBERS/"displayed_patches.csv")}">真实成员身份</a> · <a href="{relative(MEMBERS/"partner_span.csv")}">搭档身份与支持</a> · <a href="{relative(ATLAS/"word_map.csv.gz")}">完整逐词属性</a>'
    pages.append(f'<section><h2>按 ID 核对结构与成员</h2><p>{methods}</p><p>{links}</p><p>'
        '<a href="neighbors.csv.gz">全部普通中心的 10 个最近邻、ID 与距离</a> · '
        '<a href="matrix_order.csv.gz">图中行列、词 ID 及属性</a> · <a href="structure.csv">各库数值</a> · '
        f'<a href="partner_recurrence.csv">配对复现及缺失</a> · {sources}</p>'
        '<p>查一个词时，先按子库名和整数 ID 找其邻居。全中心近邻表保留低支持词；矩阵及图中近邻比仅比较双划分均有属性支持的词。'
        'S/O 配对来自同一 EEG 片段。检验 EEG 词与随后 Hb 模式的时间关联，还需在双设备同步支持内比较实际配对与保留慢变化的错位对照。'
        '另一组四比特观测词在 11 名开发被试的 6 秒延迟检验中，加入 EEG 词后双色团平均误差由 0.9096 升至 0.9202。'
        f'<a href="{relative(OUT.parent.parent/"observation_factorization/20261120_relations_v2/REPORT.md")}">四比特词表的同步与错位对照</a>。</p></section>')
    css = """@page{size:320mm 255mm;margin:9mm}body{max-width:1280px;margin:20px auto;font:16px/1.55 'Noto Sans CJK SC',sans-serif;color:#193545}
    section{margin:35px 0}img{max-width:100%;display:block;margin:auto}a{color:#00665d}h2{margin:0 0 8px}p{margin:8px 0}
    @media print{body{margin:0}section{break-after:page;margin:0}section:last-child{break-after:auto}img{max-height:194mm;max-width:100%}p{font-size:11pt}}"""
    html = '<!doctype html><html lang="zh"><meta charset="utf-8"><title>真实词模式与码本结构</title><style>'+css+'</style><body>'+''.join(pages)+'</body></html>'
    (out/'index.html').write_text(html)
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        view = browser.new_page()
        view.goto((out/'index.html').as_uri(), wait_until='networkidle')
        view.evaluate('document.fonts.ready')
        if not view.locator('img').evaluate_all('(images) => images.every(x => x.complete && x.naturalWidth > 0)'):
            raise ValueError('Missing figure in report')
        view.pdf(path=str(out/'word_structure.pdf'), prefer_css_page_size=True, print_background=True)
        browser.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='Fresh export directory')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    records = structure(output)
    report(output, records, partner_page(output))
