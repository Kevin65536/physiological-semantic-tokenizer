"""Resume the v2 audit on public train/validation records."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import json
import multiprocessing as mp
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import traceback

for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[variable]='1'
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from src.analysis import nvc_measured_audit as audit

STATE={}
MODELS=None


def record_job(job):
    global MODELS
    cfg,readers,measure,out,devices=(STATE[k] for k in ('config','readers','measure','out','devices'))
    split,key,_=job
    p=out/'records'/split/Path(*key.split('|'))
    cached=(p/'record.json').exists()
    if cached and ((p/'masked_context.csv').exists() or not any(
            r['stage2_status']=='completed' for r in json.loads((p/'record.json').read_text())['events'])):
        return key,0.
    if MODELS is None:
        worker=mp.current_process()._identity[-1]-1
        device=devices[worker%len(devices)]
        audit.torch.set_num_threads(1)
        MODELS=audit.FrozenModels(cfg,device)
        if not (out/'model_cohorts.json').exists():
            audit.write_json(out/'model_cohorts.json',MODELS.sources)
        audit.write_json(out/f'worker_{os.getpid()}.json',dict(device=device))
    t=time.monotonic()
    try:
        if cached:
            audit.complete_masked_context(cfg,readers[split],MODELS,job,p)
        else:
            audit.record_audit(cfg,readers[split],measure,MODELS,job,p)
    except Exception:
        audit.write_json(p/f'failure_{time.time_ns()}.json',dict(key=key,error=traceback.format_exc()))
        raise
    return key,time.monotonic()-t


def task_job(task):
    path,shards,name,cfg=task
    audit.analyze_task(path,shards,name,cfg)
    return name


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=audit.CONFIG)
    p.add_argument('--mode',required=True,choices=('smoke','public-dev'))
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--task-report',type=Path,help='Update the public-dev results section of the requested Markdown task report at completion')
    p.add_argument('--device',default='auto',help='cpu, cuda:N or comma-separated CUDA devices')
    args=p.parse_args(argv)
    if args.workers<1:
        p.error('workers must be positive')
    cfg=audit.load_contract(args.config)
    out=ROOT/cfg['output_namespace']/args.mode.replace('-','_')
    if args.mode=='public-dev' and not os.getenv('INVOCATION_ID'):
        p.error('public-dev must be run under a durable user systemd service')
    out.mkdir(parents=True,exist_ok=True)
    lock=(out/'controller.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if args.device=='auto':
        res=subprocess.run(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True)
        available=sorted((int(f),int(i)) for i,f in (s.split(',') for s in res.stdout.strip().splitlines())) if res.returncode==0 else []
        devices=[f'cuda:{i}' for mem,i in reversed(available) if mem>=3500] or ['cpu']
    else:
        devices=args.device.split(',')
    resolved=out/'resolved.yaml'
    if resolved.exists() and audit.yaml.safe_load(resolved.read_text())!=cfg:
        raise ValueError('existing shards have a different resolved contract')
    if not resolved.exists():
        audit.atomic_text(resolved,audit.yaml.safe_dump(cfg,sort_keys=False))
    started=time.monotonic()
    unit=next((t for t in reversed(Path('/proc/self/cgroup').read_text().strip().split('/')) if t.endswith('.service')),None)
    if args.mode=='public-dev' and not unit:
        p.error('public-dev requires a live systemd service cgroup')
    if (out/'launch.json').exists():
        previous=json.loads((out/'launch.json').read_text())
        audit.write_json(out/f"launch_{previous['invocation_id'] or int(previous['started_unix'])}.json",previous)
    audit.write_json(out/'launch.json',dict(command=[sys.executable,*sys.argv],cwd=str(Path.cwd()),unit=unit,
                      invocation_id=os.getenv('INVOCATION_ID'),log=str(out/'service.log'),workers=args.workers,
                      devices=devices,batch_events=1,blas_threads=1,mode=args.mode,started_unix=time.time(),
                      resource_basis='see resource_record.json',config=str(args.config)))
    readers={s:audit.PublicSamples(cfg,s) for s in audit.PUBLIC}
    measure=audit.CleanPhysiologyCacheIndex(ROOT/cfg['data']['measurement'])
    jobs=audit.make_jobs(readers,args.mode,cfg['audit'])
    if args.mode=='public-dev' and (len(jobs)!=616 or any(sum(map(len,r.subjects.values()))!=cfg['audit']['public_subjects'][s] for s,r in readers.items())):
        raise ValueError('public roster drift')
    STATE.update(config=cfg,readers=readers,measure=measure,out=out,devices=devices)
    failures=[]
    def progress(stage,count,total,**kw):
        record=dict(stage=stage,completed=count,total=total,elapsed_s=time.monotonic()-started,
                    peak_child_rss_mib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss/1024,**kw)
        audit.write_json(out/'progress.json',record)
        print(json.dumps(record),flush=True)
    ctx=mp.get_context('fork')
    planned_windows=sum(len(j[2]) for j in jobs)
    completed_windows=0
    progress('records',0,len(jobs),planned_windows=planned_windows)
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=ctx) as pool:
        pending={pool.submit(record_job,j):j for j in jobs}
        for count,f in enumerate(as_completed(pending),1):
            try:
                key,secs=f.result()
            except Exception:
                failures.append(dict(job=pending[f][:2],error=traceback.format_exc()))
                audit.write_json(out/'failures.json',failures)
                # Fail early for systematic model/IO errors, leaving committed shards resumable.
                for waiting in pending:
                    waiting.cancel()
                raise
            completed_windows+=len(pending[f][2])
            progress('records',count,len(jobs),last=key,record_s=secs,completed_windows=completed_windows,
                     planned_windows=planned_windows)
    shards=[]
    bytask={}
    planned_tasks={r['id']:r['task'] for split,public in readers.items() for r in public.reader.plan['samples'] if r['split']==split}
    for split,key,_ in jobs:
        path=out/'records'/split/Path(*key.split('|'))
        rec=json.loads((path/'record.json').read_text())
        rec['planned_tasks']={i:planned_tasks[i] for i in rec['planned']}
        shards.append((path,rec))
        for task in {r['task'] for r in rec['events']}:
            bytask.setdefault((key.split('|')[0],task),[]).append((path,rec))
    progress('task analyses',0,len(bytask))
    with ProcessPoolExecutor(max_workers=min(args.workers,len(bytask)),mp_context=ctx) as pool:
        pending=[pool.submit(task_job,(out,records,k[1],cfg)) for k,records in bytask.items()]
        for count,f in enumerate(as_completed(pending),1):
            progress('task analyses',count,len(bytask),last=f.result())
    dirs=[out/'tasks'/ds/t for ds,t in bytask]
    res=audit.finish_report(out,dirs,shards,cfg)
    if args.task_report is not None:
        if args.mode!='public-dev':
            raise ValueError('terminal public digest requires public-dev')
        path=args.task_report
        start='<!-- public-dev-results -->'
        end='<!-- /public-dev-results -->'
        previous=path.read_text()
        if previous.count(start)!=1 or previous.count(end)!=1:
            raise ValueError('task report missing its public results section')
        before,rest=previous.split(start)
        _,after=rest.split(end)
        terminal=f"全量审计计算和汇总已完成，用时 {(time.monotonic()-started)/3600:.2f} 小时。"+'\n\n'+audit.findings_digest(out)
        audit.atomic_text(path,before+start+'\n'+terminal+'\n'+end+after)
    progress('completed',len(jobs),len(jobs),result=res)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
