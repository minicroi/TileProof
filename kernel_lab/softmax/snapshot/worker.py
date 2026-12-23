"""GPU process. Accept only finite validated patch descriptors, never model code."""
import sys, json, random, time, importlib.util, platform, statistics, traceback
from pathlib import Path
import torch, triton
from space import source,validate,dynamic,TESTS,TARGET

def compile_plan(p):
    validate(p)
    if dynamic(p):
        raise ValueError('unsafe on concrete test shapes')
    name='trial_'+str(time.time_ns())
    path=Path(name+'.py')
    path.write_text(source(p))
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    def run(x,out):
        m,n=x.shape
        mod.softmax[(triton.cdiv(m,p['rows']),)](x,out,m,n,num_warps=p['warps'])
    return run

def evaluate(req):
    seed=req['seed']
    torch.manual_seed(seed)
    rng=random.Random(seed)
    fns={k:compile_plan(v) for k,v in req['plans'].items()}
    if req.get('eager'):
        fns['torch']=lambda x,out:torch.softmax(x,1,out=out)
    tests=[]
    failed={}
    case=req.get('case')
    if case:
        m,n,kind=case
        if not (1<=m<=65536 and 1<=n<=128):raise ValueError('outside contract')
        for plan in req['plans'].values():
            if dynamic(plan,[(m,n,0)]):raise ValueError('unsafe for test')
    for m,n,shift in ([(m,n,0)] if case else TESTS):
        x=torch.randn((m,n),device='cuda',dtype=torch.float32)+shift
        if case:
            if kind=='offset': x.add_(100.)
            elif kind=='peaked': x.mul_(12.)
            elif kind!='normal':raise ValueError(kind)
        ref=torch.softmax(x,1)
        out=torch.empty_like(x)
        for k,fn in fns.items():
            out.fill_(float('nan'))
            fn(x,out)
            err=(out-ref).abs()
            ok=torch.isclose(out,ref,rtol=1e-5,atol=1e-7)
            record=dict(key=k,m=m,n=n,shift=shift,max_abs=err.max().item() if torch.isfinite(err).all() else None)
            tests.append(record)
            if not ok.all():
                i,j=(~ok).nonzero()[0].tolist()
                failure=dict(at=[i,j],expected=ref[i,j].item(),actual=str(out[i,j].item()))
                if not case:return dict(status='mismatch',tests=tests,**failure)
                failed[k]=failure
    for k in failed:del fns[k]
    assert case or tuple(x.shape)==TARGET
    times={k:[] for k in fns}
    for fn in fns.values():
        for _ in range(10):fn(x,out)
    torch.cuda.synchronize()
    order=[]
    for _ in range(req['rounds']):
        keys=list(fns)
        rng.shuffle(keys)
        order.append(keys)
        for k in keys:
            v=triton.testing.do_bench(lambda:fns[k](x,out),warmup=20,rep=60,quantiles=[0.5])
            times[k].append(1000*float(v[0] if isinstance(v,(list,tuple)) else v))
    return dict(status='mismatch' if failed else 'ok',failed=failed,tests=tests,order=order,us=times,median={k:statistics.median(v) for k,v in times.items()})

def emit(obj):
    print('DPRESULT '+json.dumps(obj,allow_nan=False),flush=True)

if __name__=='__main__':
    emit(dict(device=torch.cuda.get_device_name(),torch=torch.__version__,triton=triton.__version__,cuda=torch.version.cuda,python=platform.python_version()))
    for line in sys.stdin:
        try:emit(evaluate(json.loads(line)))
        except Exception as e:emit(dict(status='error',error=traceback.format_exc()[-1400:]))
