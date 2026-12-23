"""Bounded DevPilot optimization controller. All model calls stay on the client."""
import difflib,json,os,statistics,time
from pathlib import Path
from .space import BASE,OPTIONS,source,smt,dynamic,validate,TARGET,TESTS

GRID=[dict(BASE,warps=w) for w in (1,2,8,16)]
ARMS=['grid','dynamic','smt']
THRESHOLD=0.02
SYSTEM="""You are DevPilot optimizing stable FP32 row softmax on RTX 3080 Ti, Triton 2.1.
Read the source, correctness failures and paired timings. Reduce GPU latency on 32771x127, preserve all shapes 1<=M<=65536, 1<=N<=128. No allocation padding.
Output one JSON object with "analysis" (brief technical rationale in Chinese), "patch" (complete six fields).
Only this bounded code rewrite grammar is supported. rows=1 keeps 1-D reduction. rows>1 rewrites indexing to 2-D row tiles, grid ceil(M/rows), reductions axis=1, broadcast denominators.
Each row spans 128 lanes. load/store masks: both guards row and col, rows guards only row, cols only col, all unmasked.
pad is masked load value. norm divide or multiply by reciprocal. warps controls launch.
Do at least one code-level rewrite, not only changing warps. Avoid duplicate patches. Use the previous feedback to repair errors or explore alternatives. No prose outside JSON."""
def compare(a,b):
    gain=1-statistics.median(a)/statistics.median(b)
    wins=sum(x<y for x,y in zip(a,b))
    return dict(gain=gain,wins=wins,accept=gain>=THRESHOLD and wins>len(b)//2)

def screen(p,arm):
    validate(p)
    result={}
    if arm=='smt':
        result['smt']=smt(p)
        if result['smt']['status']!='unsat':
            return dict(result,status='rejected_smt')
    bad=dynamic(p)
    if bad:return dict(result,status='rejected_concrete',counterexample=bad)
    return dict(result,status='ready')

def propose(arm,history,best,trace,request):
    past=[]
    for h in history:
        item={k:h[k] for k in ('plan','status','smt','counterexample','decision','error') if k in h}
        if 'gpu' in h:
            g=h['gpu']
            item.update({k:g[k] for k in ('median','at','expected','actual','error') if k in g})
            if g.get('tests'):item['last_check']=g['tests'][-1]
        past.append(item)
    context=dict(verification='bounded SMT + dynamic' if arm=='smt' else 'dynamic',allowed=OPTIONS,
                 incumbent=best,source=source(best),past=past,remaining=4-len(past))
    raw,truncated=request([dict(role='system',content=SYSTEM),dict(role='user',content=json.dumps(context))],[],trace,len(past)+1)
    if truncated:raise ValueError('truncated model output')
    obj=json.loads(raw)
    return obj['patch'],obj.get('analysis','')

def experiment(gpu,folder,request,grid=GRID):
    from tracing import Trace
    import z3
    folder=Path(folder)
    folder.mkdir(exist_ok=False)
    traces={arm:Trace() for arm in ARMS}
    logs={arm:[] for arm in ARMS}
    best={arm:BASE for arm in ARMS}
    record=dict(grid=grid,device=gpu.info,z3=z3.get_version_string(),tests=TESTS,base=BASE,threshold=THRESHOLD,log=logs,best=best)
    def save():
        record['traces']={a:t.export() for a,t in traces.items()}
        tmp=folder/'tmp.json'
        tmp.write_text(json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False))
        tmp.replace(folder/'run.json')
    record['baseline']=gpu({'base':BASE},41,eager=True)
    save()
    if record['baseline']['status']!='ok':raise RuntimeError(str(record['baseline'])[-800:])
    for t in range(4):
        for arm in ARMS[t%3:]+ARMS[:t%3]:
            h=dict(turn=t+1,incumbent=best[arm])
            started=time.monotonic()
            try:
                if arm=='grid':p,reason=grid[t],'fixed launch/tile schedule'
                else:p,reason=propose(arm,logs[arm],best[arm],traces[arm],request)
                validate(p)
                h.update(plan=p,rationale=reason,source=source(p),diff=''.join(difflib.unified_diff(
                    source(best[arm]).splitlines(True),source(p).splitlines(True),'best.py','candidate.py')))
                start_screen=time.monotonic()
                h.update(screen(p,arm))
                h['screen_ms']=1000*(time.monotonic()-start_screen)
                if p==BASE or any(r.get('plan')==p for r in logs[arm]):h.update(status='duplicate')
                if h['status']=='ready':
                    g=gpu({'incumbent':best[arm],'candidate':p},100+t)
                    h['gpu']=g
                    h['status']=g['status']
                    if g['status']=='ok':
                        decision=compare(g['us']['candidate'],g['us']['incumbent'])
                        h['decision']=decision
                        h['status']='accepted' if decision['accept'] else 'not_improved'
                        if decision['accept']:best[arm]=p
            except (ValueError,TypeError,KeyError) as exc:
                h.update(status='invalid',error=str(exc)[:300])
            finally:
                h.update(elapsed=time.monotonic()-started,retained=best[arm])
                logs[arm].append(h)
                save()
            print(arm,t+1,h.get('status'),h.get('plan'),flush=True)
    record['holdout']=gpu(dict(base=BASE,**best),20261223,rounds=11,eager=True)
    save()
    if record['holdout']['status']!='ok':raise RuntimeError('holdout failed')
    for arm in ARMS:
        (folder/(arm+'.py')).write_text(source(best[arm]))
    print(record['holdout']['median'])
    return record
