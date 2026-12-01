"""Evaluate a paid short-reference codec with path-wise validity on the DLR public cohort."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
import yaml

import train_open_dlr_short_codec as old
from run_dual_component_tokenizer import owner_lock
from src.data import load_dlr_record
from src.foundation import hb_short_masked_codec as masked
from src.foundation import hb_short_codec as codec
from src.foundation.hb_budget_codec import BudgetHBCodec
from src.utils.io import file_sha256, save_npz_atomic

CONFIG = old.CONFIG.with_name("open_dlr_short_codec_v2.yaml")
OUTPUT = old.OUTPUT.with_name("dlr_short_codec_v2")
S = codec.SHORT_PATHS


def prepare():
    manifest = json.loads(old.SOURCE.read_text())
    if manifest["status"] != "completed" or sorted(k for k,r in manifest["records"].items()
                                                  if r["status"] == "completed") != list(old.COHORT):
        raise ValueError("wrong DLR source roster")
    rows, waves = [], []
    layout = None
    for person in old.COHORT:
        record = load_dlr_record(old.ROOT, person, split="train")
        order, short_map, conversion, names, distances = old.geometry(record)
        template = [short_map.tolist(), names, distances]
        if layout is not None and template != layout:
            raise ValueError("DLR layout changed")
        layout = template
        blocks = {r["block"]: (r["optical_start_s"],r["optical_end_s"]) for r in record.blocks}
        intensity, valid = record.optical_intensity[:,order], record.optical_valid[:,order]
        for e in record.events:
            t, ref = e["optical_onset_s"], blocks[e["block"]]
            clip, status, _ = old.make_clip(record.optical_time_s, intensity, valid, t, ref, conversion, 1.)
            if status == "common_optical_quality":
                clip = np.full((len(order),60,2), np.nan, np.float32)
                for j in range(len(order)):
                    piece, _, _ = old.make_clip(record.optical_time_s, intensity[:,j:j+1], valid[:,j:j+1],
                                                t, ref, conversion[j:j+1], 1.)
                    if piece is not None:
                        clip[j] = piece[0]
            if clip is None:
                clip = np.full((len(order),60,2), np.nan, np.float32)
            live = masked.path_mask(clip)
            rows.append(dict(subject=person, block=e["block"], event=e["event"], source_status=status,
                             valid_short=int(live[:S].sum()), valid_long=int(live[S:].sum())))
            waves.append(clip)
    ledger = pd.DataFrame(rows)
    if len(ledger) != 791 or set(ledger.loc[ledger.valid_long.gt(0),"subject"]) != set(old.COHORT):
        raise ValueError("v2 did not retain original measured population")
    ledger.to_csv(OUTPUT/"support.csv", index=False)
    save_npz_atomic(OUTPUT/"prepared.npz", waves=np.array(waves), mapping=layout[0], names=layout[1])


def weights_for(valid, people):
    supported = valid.sum(1) > 0
    weight = np.zeros(len(people))
    for subject in np.unique(people):
        rows = supported & (people == subject)
        if rows.any():
            weight[rows] = 1 / rows.sum()
    return weight[:,None] * valid / np.maximum(1, valid.sum(1))[:,None]


def moments(wave, valid, weights):
    return codec.moments(wave[valid][:,None], weights[valid])


def fit_job(job):
    fold, seed, fit, held, waves, subjects, mapping, training = job
    out = OUTPUT/f"fold_{fold}_{seed}.npz"
    if out.exists():
        with np.load(out,allow_pickle=False) as d:
            np.testing.assert_array_equal(d["fit"],fit)
            np.testing.assert_array_equal(d["held"],held)
        return out
    short, long = waves[fit,:S], waves[fit,S:]
    sv, lv = masked.path_mask(short), masked.path_mask(long)
    sw, lw = weights_for(sv,subjects[fit]), weights_for(lv,subjects[fit])
    sl, ss = moments(short,sv,sw)
    ll, ls = moments(long,lv,lw)
    niter = training["max_iterations"]
    book, log = BudgetHBCodec.fit(short[sv],sw[sv],sl,ss,seed,niter)
    ids = masked.encode_paths(short,book,sv)
    zshort = (codec.decode_trajectory(ids,book) - sl)/ss
    zlong = (long-ll)/ls
    data = dict(fit=fit, held=held, long_location=ll,long_scale=ls,
                **{"short_"+k:v for k,v in asdict(book).items()})
    records = {"short":log}
    for mode in codec.MODES:
        c = masked.fit_coefficients(zshort,sv,zlong,lv,lw,mapping,mode,training["ridge"])
        term = masked.prediction(zshort,sv,mapping,mode,c)
        residual, records[mode] = BudgetHBCodec.fit((zlong-term)[lv],lw[lv],np.zeros(2,np.float32),
                                                    np.ones(2,np.float32),seed+7,niter)
        model = masked.MaskedShortCodec(mode,book,residual,ll,ls,mapping,c)
        data.update({mode+"_coarse":residual.coarse,mode+"_fine":residual.fine,mode+"_c":c,
                     mode+"_packets":model.encode(waves[held])})
    save_npz_atomic(out, **data, audit=np.array(json.dumps(records)))
    print(f"Fit {fold} seed {seed}, held {len(held)} packets",flush=True)
    return out


def metrics(y, estimate, term, short, scale):
    err = (y-estimate)/scale
    ec = err-err.mean(1,keepdims=True)
    y0 = y-y.mean(1,keepdims=True)
    s0 = short-short.mean(1,keepdims=True)
    residual = y0-(term-term.mean(1,keepdims=True))
    has_short = np.isfinite(s0).all((1,2))
    def correlation(a):
        if not has_short.any():
            return [np.nan]*2
        v, u = a[has_short], s0[has_short]
        return np.sum(v*u,(0,1))/np.maximum(1e-20,np.sqrt(np.sum(v*v,(0,1))*np.sum(u*u,(0,1))))
    return dict(nmse=(err**2).mean((0,1)),centered_nmse=(ec**2).mean((0,1)),
        end_minus_start_nmse=((err[:,-10:].mean(1)-err[:,:10].mean(1))**2).mean(0),
        relative_mse=((y-estimate)**2).mean((0,1)),
        relative_centered_variation_explained=1-(residual**2).sum((0,1))/np.maximum(1e-20,(y0**2).sum((0,1))),
        raw_short_r=correlation(y0),residual_short_r=correlation(residual),
        normalized_short_term_rms=np.sqrt(np.mean((term/scale)**2,(0,1))),
        normalized_residual_rms=np.sqrt(np.mean(((estimate-term)/scale)**2,(0,1))))


def scores(paths, waves, ledger, mapping, names):
    entries, rows = [], []
    plots = {k:np.full_like(waves[:,S:],np.nan) for k in ("independent","same_source")}
    worst = np.full(len(waves),np.nan)
    stream = OUTPUT/"packets.bin"
    tmp = stream.with_suffix(".partial")
    with tmp.open("wb") as output:
        for path in paths:
            with np.load(path,allow_pickle=False) as data:
                for mode in codec.MODES:
                    packed=data[mode+"_packets"]
                    offset=output.tell()
                    written=output.write(packed.tobytes())
                    if written != len(packed)*masked.PACKET_BYTES:
                        raise ValueError("payload length")
                    entries.append(dict(fit=path.name,mode=mode,offset=offset,size=written))
    tmp.replace(stream)
    old.save_json(OUTPUT/"packet_offsets.json",entries)
    with stream.open("rb") as inputs:
        for path in paths:
            with np.load(path, allow_pickle=False) as data:
                fold,seed=map(int,path.stem.split("_")[1:])
                held=data["held"]
                y=waves[held,S:]
                subjects=ledger.subject.to_numpy()[held]
                short=BudgetHBCodec(**{k:data["short_"+k] for k in BudgetHBCodec.__dataclass_fields__})
                ll,ls=data["long_location"],data["long_scale"]
                for entry in (v for v in entries if v["fit"]==path.name):
                    mode=entry["mode"]
                    residual=BudgetHBCodec(np.zeros(2,np.float32),np.ones(2,np.float32),
                        short.coarse_basis,short.fine_basis,data[mode+"_coarse"],data[mode+"_fine"])
                    model=masked.MaskedShortCodec(mode,short,residual,ll,ls,mapping,data[mode+"_c"])
                    inputs.seek(entry["offset"])
                    packet=np.frombuffer(inputs.read(entry["size"]),dtype=np.uint8).reshape(-1,masked.PACKET_BYTES)
                    np.testing.assert_array_equal(model.encode(waves[held]),packet)
                    for intervention in ([None,"zero","wrong"] if mode=="same_source" else [None]):
                        name={None:mode,"zero":"same_source_no_term","wrong":"same_source_wrong_term"}[intervention]
                        reconstruction,_,term,flags=model.decode(packet,intervention)
                        np.testing.assert_array_equal(flags,masked.path_mask(waves[held]))
                        if seed==1201 and name in plots:
                            plots[name][held]=reconstruction
                            if name=="independent":
                                sq=((y-reconstruction)/ls)**2
                                worst[held]=np.nansum(sq,(1,2,3))/np.maximum(1,np.isfinite(sq).sum((1,2,3)))
                        for subject in np.unique(subjects):
                            for j,source in enumerate(mapping):
                                available=flags[:,S+j] & (subjects==subject)
                                for criterion, ix in (("available_long",available),
                                    ("both_references",available & flags[:,source] & flags[:,(source+4)%S])):
                                    if not ix.any():
                                        continue
                                    m=metrics(y[ix,j],reconstruction[ix,j],term[ix,j],waves[held[ix],source],ls)
                                    for c,color in enumerate(old.COLORS_NAMES):
                                        src,det=names[S+j]
                                        rows.append(dict(support=criterion,subject=subject,mode=name,fold=fold,
                                            seed=seed,pair=f"S{src}-D{det}",color=color,events=int(ix.sum()),
                                            **{k:float(v[c]) for k,v in m.items()}))
    return pd.DataFrame(rows),plots,worst,stream


def figures(people,waves,plots,worst,ledger,names):
    raw=people[people.support=="available_long"].pivot(index="subject",columns="mode",values="nmse")
    fig,ax=plt.subplots(figsize=(8,4.2))
    for who,r in raw.iterrows():
        ax.plot(range(5),r[list(codec.MODES)],"o-",label=who,alpha=.75)
    ax.set_xticks(range(5),["Independent","Temporal","Same source","Rotated source","Global short"])
    ax.set_ylabel("Long-path referenced waveform NMSE")
    ax.legend(ncol=5,fontsize=7,title="Participant")
    fig.tight_layout();fig.savefig(OUTPUT/"people.png",dpi=240);plt.close(fig)
    j=0
    valid=np.flatnonzero(masked.path_mask(waves[:,S:])[:,j])
    hard=valid[np.argmax(worst[valid])]
    first=next(i for i in valid if i!=hard)
    random=np.random.default_rng(1201).choice(np.setdiff1d(valid,[first,hard]))
    x=np.arange(60)/10+.05
    fig,axes=plt.subplots(2,3,figsize=(11,5.4),constrained_layout=True)
    case=[]
    for col,(i,rule) in enumerate(zip([first,random,hard],["first distinct","seeded random","highest independent error"],strict=True)):
        case.append(dict(selection=rule,row=int(i),**ledger.iloc[i].to_dict()))
        for c in range(2):
            ax=axes[c,col]; ax.plot(x,waves[i,S+j,:,c],"k-",label="Measured")
            for mode,style in (("independent","--"),("same_source",":")):
                ax.plot(x,plots[mode][i,j,:,c],style,label=mode.replace("_"," "))
            ax.set_ylabel(f"{old.COLORS_NAMES[c]} (relative)");ax.set_xlabel("Seconds after code 2")
            if not c:ax.set_title(rule)
    axes[0,0].legend(fontsize=7)
    fig.suptitle(f"S{names[S+j,0]}-D{names[S+j,1]} optical path (local vertical scales)")
    fig.savefig(OUTPUT/"waveform_cases.png",dpi=240);plt.close(fig)
    pd.DataFrame(case).to_csv(OUTPUT/"cases.csv",index=False)


def run():
    cfg=yaml.safe_load(CONFIG.read_text())
    cfg1=old.configuration(old.CONFIG)
    if (cfg["predecessor"]!=old.CONFIG.name or old.ROOT/cfg["output"]!=OUTPUT
            or cfg["packet"]!=dict(bytes=42,header_bits=4,data_bits=300,measured_path_flags=25,padding_bits=7)
            or cfg["scope"]!=dict(split="train",planned_subjects=9,planned_events=791,role="exploratory_grouped_person")):
        raise ValueError("invalid versioned DLR support")
    old.source_contract()
    identity={p.name:file_sha256(p) for p in [old.SOURCE,CONFIG,old.CONFIG,Path(__file__),Path(old.__file__),
                                               Path(codec.__file__),Path(masked.__file__)]}
    started=time.monotonic()
    with owner_lock(OUTPUT):
        receipt=OUTPUT/"resolved.json"
        if receipt.exists() and json.loads(receipt.read_text())["identity"]!=identity:
            raise ValueError("masked codec identity changed")
        old.save_json(receipt,dict(identity=identity,contract=cfg,base=cfg1))
        if (OUTPUT/"summary.json").exists():return
        if not (OUTPUT/"prepared.npz").exists():prepare()
        ledger=pd.read_csv(OUTPUT/"support.csv",dtype={"subject":str})
        with np.load(OUTPUT/"prepared.npz",allow_pickle=False) as f:
            waves,mapping,names=(f[k] for k in ("waves","mapping","names"))
        people=ledger.subject.to_numpy(); jobs=[]
        for (fold,(fit,held)),seed in product(enumerate(GroupKFold(3).split(waves,groups=people)),cfg1["training"]["paired_seeds"]):
            if set(people[fit])&set(people[held]):raise ValueError("people overlap")
            jobs.append((fold,seed,fit,held,waves,people,mapping,cfg1["training"]))
        with threadpool_limits(1),ThreadPoolExecutor(max_workers=cfg1["training"]["workers"]) as pool:
            paths=list(pool.map(fit_job,jobs))
        frame,predicted,worst,stream=scores(paths,waves,ledger,mapping,names)
        frame.to_csv(OUTPUT/"person_path_scores.csv",index=False)
        people_tables=[]; contrasts=[]
        for label,group in frame.groupby("support"):
            person,diff=old.summarize(group,cfg1["evaluation"])
            people_tables.append(person.assign(support=label))
            contrasts.append(diff.assign(support=label))
        person=pd.concat(people_tables); diff=pd.concat(contrasts)
        person.to_csv(OUTPUT/"people.csv",index=False);diff.to_csv(OUTPUT/"contrasts.csv",index=False)
        figures(person,waves,predicted,worst,ledger,names)
        main=diff.query("support=='available_long' and color=='two_color' and metric=='nmse'")
        old.save_json(OUTPUT/"summary.json",dict(status="completed",experiment_id=cfg["experiment_id"],
            source=identity,planned_events=len(ledger),scored_events=int(ledger.valid_long.gt(0).sum()),
            people=int(ledger.subject.nunique()),long_path_clips=int(ledger.valid_long.sum()),
            short_path_clips=int(ledger.valid_short.sum()),emitted_payload_bytes=masked.PACKET_BYTES,
            packets_tested=stream.stat().st_size//masked.PACKET_BYTES,packet_sha256=file_sha256(stream),
            primary=main.to_dict("records"),averages=person.groupby(["support","mode"]).mean(numeric_only=True)
                .reset_index().to_dict("records"),elapsed_s=time.monotonic()-started))

if __name__=="__main__":
    run()
