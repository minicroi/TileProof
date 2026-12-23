"""One fixed follow-up study. Additional repair request is not an optimization trial."""
import json, difflib, time, hashlib
from pathlib import Path
from .space import BASE, OPTIONS, smt, source, validate
from .driver import experiment,screen,compare,SYSTEM
from .replay import read,ROOT
from tracing import Trace

SHAPES=[(512,32),(513,33),(4096,64),(4099,63),(8191,97),(16384,128),(32769,127),(65535,125)]
KINDS=['normal','offset','peaked']
SCHEDULE=[dict(BASE,rows=r,warps=w) for r,w in ((1,1),(2,2),(4,4),(8,4))]
CASES=[[m,n,k] for m,n in SHAPES for k in KINDS]


def write(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False))
    tmp.replace(path)


def rescue(gpu,path,request):
    old=read()
    bad=old['log']['dynamic'][1]
    p=bad['plan']
    witness=smt(p)
    assert witness['status']=='sat'
    t=Trace()
    record=dict(origin='live/run.json dynamic #2',original=bad,original_model=old['traces']['dynamic']['events'][1],witness=witness)
    context=dict(current=bad['source'],patch=p,allowed=OPTIONS,solver_counterexample=witness,
                 task='Repair the access fault demonstrated by Z3. Preserve valid partial tiles and numerical behavior. Explain what failed and give a complete corrected patch.')
    try:
        raw,cut=request([dict(role='system',content=SYSTEM),dict(role='user',content=json.dumps(context))],[],t,1)
        if cut:raise ValueError('truncated')
        q=json.loads(raw)['patch']
        validate(q)
        record.update(plan=q,source=source(q),diff=''.join(difflib.unified_diff(bad['source'].splitlines(True),source(q).splitlines(True),'bad','fixed')),**screen(q,'smt'))
        if record['status']=='ready':
            g=gpu({'base':BASE,'previous':bad['incumbent'],'repair':q},932,rounds=7)
            record.update(gpu=g,status=g['status'])
            if g['status']=='ok':
                record['decision']=compare(g['us']['repair'],g['us']['previous'])
    except Exception as exc:record.update(status='error',error=str(exc)[:250])
    finally:
        record['trace']=t.export()
        write(path/'repair.json',record)
        print('repair',record['status'],flush=True)


def generalize(gpu,path,plans):
    # Identical executable plans share one measurement. No re-selection per shape.
    distinct={}
    aliases={}
    for name,p in plans.items():
        key=next((k for k,v in distinct.items() if v==p),name)
        distinct[key]=p
        aliases[name]=key
    write(path/'frozen.json',dict(plans=plans,aliases=aliases,device=gpu.info))
    for i,case in enumerate(CASES):
        file=path/f'case-{i:02}.json'
        if file.exists():continue
        result=gpu(distinct,9000+i,rounds=5,eager=True,case=case)
        write(file,result)
        print(i,case,result['status'],result.get('median'),flush=True)


def run(gpu,path,request):
    path.mkdir()
    cfg=dict(schedule=SCHEDULE,cases=CASES,shape_seed_start=9000,budget=4,repair_budget=1,
             source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob('*.py')})
    write(path/'config.json',cfg)
    result=experiment(gpu,path/'search',request,grid=SCHEDULE)
    rescue(gpu,path,request)
    plans=dict(base=BASE,**result['best'])
    plans.update({'old_'+k:v for k,v in read()['best'].items()})
    generalize(gpu,path,plans)
