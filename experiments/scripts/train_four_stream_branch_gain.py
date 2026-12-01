"""Train-only cross-fitted screen of independent branches' code-only alpha gains."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
import yaml

import train_four_stream_decoder_alpha as previous
from run_dual_component_tokenizer import _state_refinement_loss, owner_lock
from src.analysis.dual_component_tokenizer import base_training_metrics
from src.foundation.four_stream_branch_gain import BANDS, IntegerAlphaDecoder, VoltageBranchGain, condition_branch
from src.utils.io import file_sha256, save_npz_atomic, write_json


ROOT = previous.ROOT
CONFIG = previous.CONFIG.with_name("four_stream_branch_gain_v7.yaml")
ARMS = ("static_optimized", "conditional")


def contract(path):
    cfg = yaml.safe_load(path.read_text())
    old_path = path.with_name(cfg["parent_screen"])
    old, old_out, anchor = previous.contract(old_path)
    if (cfg["scope"] != old["scope"] or cfg["seeds"] != old["seeds"] or cfg["folds"] != old["folds"]
            or tuple(cfg["arms"]) != ARMS or tuple(map(tuple,cfg["gain"]["bands_hz"])) != BANDS
            or cfg["gain"]["adjusted_band_hz"] != [8,13]):
        raise ValueError("branch gain changed inherited support, reference, or synthesis band")
    out = (ROOT / cfg["output"]).resolve()
    if out.parent != old_out.parent or out == old_out:
        raise ValueError("branch gain must use a new continuation run")
    return cfg, old, anchor, old_path, out


@lru_cache(maxsize=1)
def setup(old_path):
    parent, g0, events, refs, identity = previous.inputs(old_path)
    for task, part in g0.items():
        reconstructed = previous.decode_panel(parent.nets[0], part["ids"])
        cropped = {branch: reconstructed[branch].clone() for branch in "SO"}
        part["reconstructed"] = cropped
        part["conditioning"] = {branch: condition_branch(cropped[branch]) for branch in "SO"}
    return parent, g0, events, refs, identity


def new_decoder(cfg, net, g0, held, conditional, seed):
    features = {branch: [] for branch in "SO"}
    for task, part in g0.items():
        fit = ~part["events"].subject.isin(held[task]).to_numpy()
        for branch in "SO":
            features[branch].append(part["conditioning"][branch][0][fit].flatten(0,2))
    options = cfg["gain"]
    modules = {}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for branch, arrays in features.items():
            x = torch.cat(arrays)
            modules[branch] = VoltageBranchGain(x.mean(0),x.std(0,unbiased=False).clamp_min(1e-6),
                hidden=options["hidden_width"],bound=options["maximum_amplitude_ratio"],
                smooth=options["smoothing_samples"],conditional=conditional)
    return IntegerAlphaDecoder(net, modules)


def g0_truth(part, crops):
    indices = (4 * crops[:,None] + np.arange(4)).ravel()
    measured = {key: value[indices] for key,value in part["wave"].items()}
    measured.update(o=measured["x"]-measured["s"],mask=torch.ones_like(measured["x"],dtype=torch.bool))
    scales = part["scale"][indices].reshape(-1,4)
    return measured,scales


def centered(x,dim):
    return (x-x.mean(dim,keepdim=True)).square().mean()


def objective(decoder, part, crops, sigma, cfg):
    truth,scale = g0_truth(part,crops)
    predicted = {}
    for branch in "SO":
        f, carrier = (v[crops] for v in part["conditioning"][branch])
        wave = part["reconstructed"][branch][crops]
        predicted[branch] = decoder.calibrations[branch](wave,f,carrier).flatten(0,1)
    predicted["sum"] = predicted["S"]+predicted["O"]
    predicted["commitment"] = truth["x"].new_zeros(())
    wave_cost, terms = _state_refinement_loss(predicted,truth,dict(sum_weight=.5,derivative_weight=.1))
    result = {}
    for fitted, target in (("sum","x"),("S","s"),("O","o")):
        x,y = [previous.band_log(v.reshape(-1,4,15,400),scale,[[8,13]])[...,0] for v in (predicted[fitted],truth[target])]
        result[fitted]=(x-y)/sigma[None,:,None]
    tr=cfg["training"]
    x = result["sum"]
    shape = x.mean(2).reshape(tr["people_per_step"],tr["crops_per_record"],4)
    around = centered(shape,1)
    absolute = x.square().mean()
    within = centered(x,2)
    branch = (result["S"].square().mean()+result["O"].square().mean())/2
    loss = (wave_cost+tr["weight_absolute_X_alpha"]*absolute+tr["weight_within_window_X_alpha"]*within
            +tr["weight_across_window_X_alpha"]*around+tr["weight_teacher_branch_alpha"]*branch)
    return loss,{k:float(v.detach()) for k,v in dict(terms,absolute_alpha=absolute,across_window=around,
                                                      within_window=within,teacher_branch_alpha=branch).items()}


def draw(groups,seed,fold,step,tr):
    rng=np.random.default_rng(np.random.SeedSequence([seed,fold,step]))
    crops=[]
    for i in rng.choice(len(groups),size=tr["people_per_step"],replace=False):
        records=groups[i]; pool=records[rng.integers(len(records))]
        n=tr["crops_per_record"]
        crops.extend(rng.choice(pool,n,replace=len(pool)<n))
    return np.asarray(crops)


def fit_arm(parent,g0,cfg,held,allocation,seed,fold,name,out,identity):
    tr=cfg["training"]
    decoder=new_decoder(cfg,parent.nets[0],g0,held,name=="conditional",seed)
    selected=[p for p in decoder.calibrations.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(selected,lr=tr["lr"],weight_decay=0)
    out.mkdir(exist_ok=True,parents=True)
    checkpoint=out/"checkpoint.pt"
    identity=dict(identity,arm=name,seed=seed,fold=fold)
    progress=[];step=0
    if checkpoint.is_file():
        saved=torch.load(checkpoint,map_location="cpu",weights_only=True)
        if saved["identity"]!=identity:
            raise ValueError("mismatched branch-gain checkpoint")
        decoder.calibrations.load_state_dict(saved["calibrations"])
        optimizer.load_state_dict(saved["optimizer"])
        step,progress=saved["step"],saved["progress"]
    start=time.monotonic()
    for i in range(step,tr["steps"]):
        task=tuple(g0)[i%len(g0)]
        groups,sigma=allocation[task]
        crops=draw(groups,seed,fold,i,tr)
        optimizer.zero_grad(set_to_none=True)
        loss,terms=objective(decoder,g0[task],crops,sigma,cfg)
        loss.backward()
        nn.utils.clip_grad_norm_(selected,tr["gradient_clip"],error_if_nonfinite=True)
        optimizer.step()
        progress.append(dict(task=task,positions=crops.tolist(),total=loss.item(),**terms))
        if (i+1)%tr["checkpoint_interval"]==0 or i+1==tr["steps"]:
            previous.fixed.checkpoint(checkpoint,dict(identity=identity,step=i+1,calibrations=decoder.calibrations.state_dict(),
                progress=progress,optimizer=optimizer.state_dict()))
            print(f"branch gain {seed}/{fold} {name}: {i+1}/{tr['steps']} {time.monotonic()-start:.1f}s",flush=True)
    write_json(out/"done.json",dict(status="completed",identity=identity,step=tr["steps"],
          optimizer_parameters=sum(p.numel() for p in selected),checkpoint=file_sha256(checkpoint)))
    return decoder,[(row["task"],row["positions"]) for row in progress]


def alpha_affine(fit_pred,fit_y,test_pred,meta):
    weights=1/meta.groupby("subject").subject.transform("size").to_numpy()
    x,y=[np.asarray(v).mean(2) for v in (fit_pred,fit_y)]
    xx,yy=[np.average(v,axis=0,weights=weights) for v in (x,y)]
    variance=np.average((x-xx)**2,axis=0,weights=weights)
    cov=np.average((x-xx)*(y-yy),axis=0,weights=weights)
    slope=np.divide(cov,variance,out=np.zeros_like(cov),where=variance>1e-8)
    return (np.asarray(test_pred)-xx[None,:,None])*slope[None,:,None]+yy[None,:,None],slope


def common_support(truth,meta,variance,spec):
    rows=[]
    for (person,record),members in meta.groupby(["subject","record"]):
        ix=members.index.to_numpy()
        x=truth[ix].mean(2)
        y=(x-x.mean(0))/np.sqrt(variance)
        if len(ix)<spec["min_events_per_record"]:
            status="too_few_events"
        elif not np.isfinite(y).all() or np.sum(y*y)<=spec["degenerate_record_variance"]:
            status="degenerate_measured_variance"
        else:
            status="eligible"
        rows.append((person,record,ix,status))
    return rows


def score_supported(pred,truth,variance,support,spec):
    scale=np.sqrt(variance)
    floor=spec["degenerate_record_variance"]
    rows=[]
    for person,record,ix,eligibility in support:
        row=dict(subject=person,record=record,events=len(ix),eligibility=eligibility)
        if eligibility=="eligible":
            Y,X=[w[ix].mean(2) for w in (truth,pred)]
            y,x=[(w-w.mean(0))/scale for w in (Y,X)]
            r=previous.corr(x,y,floor)
            xy=[(w[ix]-w[ix].mean(2,keepdims=True))/scale[None,:,None] for w in (truth,pred)]
            status="scored" if np.isfinite(r) else "constant_forecast" if np.isfinite(x).all() else "nonfinite_forecast"
            row.update(status=status,corr=r if status=="scored" else 0.0 if status=="constant_forecast" else np.nan,
                       strict_pearson=r,nmse=float(np.mean((y-x)**2)),bias_db=float((X-Y).mean()),
                       within_window_corr=previous.corr(*xy,floor),within_window_nmse=float(np.mean((xy[0]-xy[1])**2)))
        else:
            row.update(status=eligibility,corr=np.nan,strict_pearson=np.nan,nmse=np.nan,bias_db=np.nan,
                       within_window_corr=np.nan,within_window_nmse=np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def fold_score(cfg,old,task,held,data,refs,g0,models,parent,out,seed,fold):
    spec=old["screen"]
    ev=data["meta"].subject.isin(held).to_numpy(); fit=~ev
    meta=data["meta"][ev].reset_index(drop=True)
    scale=data["scale"]; bands=cfg["gain"]["bands_hz"]
    alpha=previous.ALPHA
    raw_hat=previous.band_log(refs["sum"],scale,bands).numpy(); raw=data["targets"].numpy()
    variance=raw[fit,...,alpha].mean(2).var(0)
    if (variance<=1e-8).any():
        raise ValueError("degenerate fitting alpha variance")
    support=common_support(raw[ev,...,alpha],meta,variance,spec)
    gains=previous.fixed_gains(raw_hat[fit],raw[fit],data["meta"][fit])
    affine,slope=alpha_affine(raw_hat[fit,...,alpha],raw[fit,...,alpha],raw_hat[ev,...,alpha],data["meta"][fit])
    static={k:previous.apply_gains(refs[k][ev],gains,bands) for k in "SO"}
    static["sum"]=static["S"]+static["O"]
    forecasts={"parent":{k:v[ev] for k,v in refs.items()},"constant_voltage_gain":static}
    for name,decoder in models.items():
        forecasts[name]=previous.decode_panel(decoder,data["ids"][ev])
    arrays={"events":meta.id.to_numpy(dtype=str),"measured_db":raw[ev],"gain":gains,"affine_slope":slope,
            "train_window_alpha_variance":variance,"ids":data["ids"][ev],"train_affine_alpha_db":affine}
    stats=[]; diag=[]
    for name,result in forecasts.items():
        pred=previous.band_log(result["sum"],scale[ev],bands).numpy()
        stats.append(score_supported(pred[...,alpha],raw[ev,...,alpha],variance,support,spec).assign(arm=name))
        phase,cross=previous.alpha_cross_phase(result,data["eeg"][ev],scale[ev])
        arrays[f"{name}_db"]=pred
        arrays[f"{name}_alpha_phase_similarity"]=phase
        arrays[f"{name}_alpha_cross_term_uv2"]=cross
        for person,part in meta.groupby("subject"):
            ix=part.index.to_numpy()
            error=(pred-raw[ev])[ix]
            diag.append(dict(subject=person,arm=name,phase_similarity=float(phase[ix].mean()),cross_term=float(cross[ix].mean()),
                     **{f"bias_{l}_{h}_db":float(error[...,i].mean()) for i,(l,h) in enumerate(bands)}))
    stats.append(score_supported(affine,raw[ev,...,alpha],variance,support,spec).assign(arm="train_affine_alpha"))
    pd.concat(stats,ignore_index=True).assign(task=task,seed=seed,fold=fold).to_csv(out/f"{task}_records.csv",index=False)
    pd.DataFrame(diag).assign(task=task,seed=seed,fold=fold).to_csv(out/f"{task}_bands_phase.csv",index=False)
    save_npz_atomic(out/f"{task}_predictions.npz",**arrays)

    # All complete held G0 anchors enter the voltage guards independently of the task-score record screen.
    g0_ix=np.flatnonzero(g0["events"].subject.isin(held))
    physical,scales=g0_truth(g0,g0_ix)
    physical={k: v.numpy() for k,v in physical.items()}
    viz=[]
    for name,decoder in {"parent":parent.nets[0],**models}.items():
        decoded=previous.decode_panel(decoder,g0["ids"][g0_ix])
        numeric=base_training_metrics({k:v.flatten(0,1).numpy() for k,v in decoded.items()},physical,1)
        who=np.repeat(g0["events"].subject.iloc[g0_ix].to_numpy(),4)
        for index,component in enumerate("XSO"):
            viz.append(pd.DataFrame(dict(subject=who,arm=name,component=component,
                  nmse=numeric["nmse"][:,index,0],corr=numeric["correlation"][:,index,0])))
    pd.concat(viz,ignore_index=True).assign(task=task,seed=seed,fold=fold).to_csv(out/f"{task}_voltage.csv.gz",index=False)


def fit_fold(path,seed,fold):
    cfg,old,_,old_path,root=contract(path)
    out=root/f"seed_{seed}"/f"fold_{fold}"
    with owner_lock(out):
        parent,g0,data,refs,parent_identity=setup(old_path)
        identity=dict(parent_identity,config=file_sha256(path),source=file_sha256(Path(__file__)),
            gains=file_sha256(ROOT/"src/foundation/four_stream_branch_gain.py"))
        terminal=out/"summary.json"
        if terminal.is_file():
            status=previous.fixed.base.read(terminal)
            if status["status"]!="completed" or status["identity"]!=identity:
                raise ValueError("fold identity changed")
            return out
        split={task:previous.split_people(part["meta"],seed,cfg["folds"])[fold] for task,part in data.items()}
        allocation=dict(previous.fit_allocation(g0,split))
        evidence={}; models={}
        orig={name:x.clone() for name,x in parent.state_dict().items()}
        for arm in ARMS:
            models[arm],evidence[arm]=fit_arm(parent,g0,cfg,split,allocation,seed,fold,arm,out/arm,identity)
        if evidence["conditional"]!=evidence["static_optimized"] or any(not torch.equal(v,orig[k]) for k,v in parent.state_dict().items()):
            raise ValueError("fixed parent state or paired anchor draws changed")
        pd.concat([g0[task]["events"].iloc[ix].assign(step=i) for i,(task,ix) in enumerate(evidence["conditional"],1)],
                  ignore_index=True).to_csv(out/"same_draws.csv.gz",index=False)
        for task in old["tasks"]:
            fold_score(cfg,old,task,split[task],data[task],refs[task],g0[task],models,parent,out,seed,fold)
        write_json(terminal,dict(status="completed",identity=identity,held_people=split,exact_fixed_ids=True,
                                identical_frozen_parent=True,paired_training_draws=True))
        print(f"branch gain {seed}/{fold}: scored both tasks",flush=True)
    return out


def summarize(cfg,old,anchor,out,folders):
    scores=pd.concat([pd.read_csv(f/f"{task}_records.csv") for f in folders for task in old["tasks"]],ignore_index=True)
    voltage=pd.concat([pd.read_csv(f/f"{task}_voltage.csv.gz") for f in folders for task in old["tasks"]],ignore_index=True)
    common=scores[scores.eligibility.eq("eligible")]
    by=(common.groupby(["task","seed","arm","subject"]).agg(alignment=("corr","mean"),nmse=("nmse","mean"),
        strict_pearson=("strict_pearson","mean"),within_window_corr=("within_window_corr","mean"),bias_db=("bias_db","mean"),
        records=("record","size"),constant=("status",lambda v:v.eq("constant_forecast").sum()),
        valid=("status",lambda v: v.isin(["scored","constant_forecast"]).all())).reset_index())
    checks=[]; pairs=[]; people=[]; margins=old["screen"]
    for (task,seed), data in by.groupby(["task","seed"]):
        frame=data.set_index(["arm","subject"]); y=frame.loc["conditional"]
        total=scores.loc[scores.task.eq(task)&scores.seed.eq(seed),"subject"].nunique()
        for ref in cfg["screen"]["reference"]:
            x=frame.loc[ref]
            if not y.index.equals(x.index):
                raise ValueError("comparison people changed")
            coverage=len(y)==total and y.valid.all() and x.valid.all()
            dr=y.alignment-x.alignment; dn=x.nmse-y.nmse
            pass_full=(dr.mean()>=margins["corr_increase"] and dn.mean()>=margins["centered_nmse_reduction"]
              and min(dr.gt(0).mean(),dn.gt(0).mean())>=margins["positive_people_fraction"])
            companion=(dr.mean()>=-margins["companion_corr_loss_max"] and dn.mean()>=-margins["companion_centered_nmse_increase_max"])
            checks.append(dict(task=task,seed=int(seed),reference=ref,people=len(y),planned=int(total),
                corr_gain=float(dr.mean()),nmse_reduction=float(dn.mean()),corr_positive=int(dr.gt(0).sum()),
                nmse_positive=int(dn.gt(0).sum()),constant_reference_records=int(x.constant.sum()),
                passed=bool(coverage and (pass_full if task==margins["primary"] else companion))))
            people.append(pd.DataFrame(dict(subject=y.index,corr_gain=dr,nmse_reduction=dn)).assign(task=task,seed=seed,reference=ref))
    metrics=voltage.groupby(["task","seed","arm","subject","component"])[["nmse","corr"]].mean().groupby(level=[0,1,2,4]).mean()
    limits=anchor["guardrails"]
    for task in old["tasks"]:
        for seed in cfg["seeds"]:
            parent,candidate=[metrics.loc[(task,seed,a)] for a in ("parent","conditional")]
            comp=candidate.nmse/parent.nmse-1
            macro=candidate.nmse.mean()/parent.nmse.mean()-1
            corr=candidate["corr"]-parent["corr"]
            pairs.append(dict(task=task,seed=seed,macro_nmse_relative=float(macro),relative_nmse=comp.to_dict(),
                 corr_change=corr.to_dict(),passed=bool(macro<=limits["macro_nmse_relative_increase_max"]
              and comp.max()<=limits["component_nmse_relative_increase_max"] and corr.min()>=-limits["component_correlation_drop_max"])))
    scores.to_csv(out/"records.csv",index=False); by.to_csv(out/"people.csv",index=False)
    pd.concat(people,ignore_index=True).to_csv(out/"paired_people.csv",index=False)
    pd.DataFrame(checks).to_csv(out/"paired_scores.csv",index=False)
    write_json(out/"summary.json",dict(status="completed",fits=2*len(folders),train_only=True,paired=checks,voltage=pairs,
          admitted_to_development=all(row["passed"] for row in [*checks,*pairs])))


def synthetic(cfg):
    rng=torch.Generator().manual_seed(631)
    p=torch.randn((8,4,15,400),generator=rng)
    f,z=condition_branch(p)
    opts=cfg["gain"]
    helper=VoltageBranchGain(f.flatten(0,2).mean(0),f.flatten(0,2).std(0),hidden=opts["hidden_width"],
                              bound=opts["maximum_amplitude_ratio"],smooth=opts["smoothing_samples"],conditional=True)
    torch.testing.assert_close(helper(p,f,z),p,atol=0,rtol=0)
    optimizer=torch.optim.AdamW(helper.parameters(),lr=cfg["training"]["lr"])
    start=time.monotonic()
    for _ in range(8):
        optimizer.zero_grad(set_to_none=True)
        estimate=helper(p,f,z)
        (estimate.square().mean()).backward()
        optimizer.step()
    assert (p!=helper(p,f,z)).any()
    print(f"synthetic decoder residual group learned: {(time.monotonic()-start)/8:.4f}s/step",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("check","synthetic","screen"))
    parser.add_argument("--config",type=Path,default=CONFIG)
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--threads",type=int,default=4)
    args=parser.parse_args()
    cfg,old,anchor,_,out=contract(args.config)
    if args.stage=="check":
        print(cfg["experiment_id"])
        return
    if args.stage=="synthetic":
        previous.label.worker_threads(args.threads)
        synthetic(cfg)
        return
    with owner_lock(out):
        resolved=out/"resolved.yaml"
        if resolved.exists() and resolved.read_bytes()!=args.config.read_bytes():
            raise ValueError("frozen run contract changed")
        resolved.write_bytes(args.config.read_bytes())
        jobs=[(seed,fold) for seed in cfg["seeds"] for fold in range(cfg["folds"])]
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=get_context("spawn"),initializer=previous.label.worker_threads,
                                 initargs=(args.threads,)) as pool:
            pending={pool.submit(fit_fold,args.config,*job):job for job in jobs}
            done={}; failed=[]
            for future in as_completed(pending):
                job=pending[future]
                try:
                    done[job]=future.result()
                except Exception as error:
                    print(f"branch-gain {job} failed: {error!r}",flush=True)
                    failed.append(dict(seed=job[0],fold=job[1],exception=repr(error)))
        if failed:
            write_json(out/"failed.json",dict(status="incomplete",failures=failed))
            raise RuntimeError(f"{len(failed)} branch-gain folds failed")
        summarize(cfg,old,anchor,out,[done[job] for job in jobs])


if __name__=="__main__":
    main()
