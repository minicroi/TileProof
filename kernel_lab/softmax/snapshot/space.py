"""Closed patch language for contiguous row-wise softmax. No generated Python accepted."""
import itertools

BASE = dict(rows=1, warps=4, load="both", store="both", pad="-inf", norm="divide")
OPTIONS = dict(rows=(1,2,4,8,16,32),warps=(1,2,4,8,16),load=("both","cols","rows","all"),
               store=("both","cols","rows","all"),pad=("-inf","zero"),norm=("divide","reciprocal"))
TARGET = (32771,127)
TESTS = [(1,1,0),(3,31,100),(7,64,-120),(17,128,0),(65,97,0),(257,127,0),(*TARGET,0)]


def validate(p):
    if not isinstance(p,dict) or set(p)!=set(OPTIONS):
        raise ValueError('Provide exactly the six fields')
    for k,vals in OPTIONS.items():
        if type(p[k])!=type(vals[0]) or p[k] not in vals:
            raise ValueError('Invalid '+k)


def source(p):
    validate(p)
    r=p['rows']
    masks={'both':'(row < M) & (col < N)','cols':'col < N','rows':'row < M','all':'col >= 0'}
    pad = "-float('inf')" if p['pad']=='-inf' else '0.0'
    if r==1:
        pos="row = tl.program_id(0)\n    col = tl.arange(0, 128)"
        axis,expand=0,''
    else:
        pos=f"row = tl.program_id(0) * {r} + tl.arange(0, {r})[:, None]\n    col = tl.arange(0, 128)[None, :]"
        axis,expand=1,'[:, None]'
    norm="e / denom" if p['norm']=='divide' else "e * (1.0 / denom)"
    return f"""import triton
import triton.language as tl

@triton.jit
def softmax(X, Y, M, N):
    {pos}
    idx = row * N + col
    x = tl.load(X + idx, mask={masks[p['load']]}, other={pad})
    z = x - tl.max(x, axis={axis}){expand}
    e = tl.exp(z)
    denom = tl.sum(e, axis={axis}){expand}
    out = {norm}
    tl.store(Y + idx, out, mask={masks[p['store']]})
"""


def dynamic(p,tests=TESTS):
    # Concrete dry-run of the last tile/corner on each actual input. For these
    # monotone predicates the largest enabled row and column suffice.
    for m,n,_ in tests:
        for op in ('load','store'):
            mask=p[op]
            i=m-1 if mask in ('both','rows') else ((m-1)//p['rows']+1)*p['rows']-1
            j=n-1 if mask in ('both','cols') else 127
            if i>=m or j>=n:
                return dict(op=op,M=m,N=n,row=i,col=j,index=i*n+j)
    return None


def smt(p):
    import z3 as z
    m,n,pid,lane,j=z.Ints('M N pid lane col')
    r=p['rows']
    i=pid*r+lane
    s=z.Solver()
    s.set(timeout=3000)
    s.add(1<=m,m<=65536,1<=n,n<=128,pid>=0,pid*r<m,0<=lane,lane<r,0<=j,j<128)
    for op in ('load','store'):
        s.push()
        s.add({'both':z.And(i<m,j<n),'rows':i<m,'cols':j<n,'all':True}[p[op]])
        # Row-local validity is stronger than flat allocation bounds.
        s.add(z.Or(i<0,i>=m,j<0,j>=n))
        result=s.check()
        if result==z.sat:
            model=s.model()
            w={str(x):model.eval(x,model_completion=True).as_long() for x in (m,n,pid,lane,j)}
            w['row']=w['pid']*r+w['lane']
            w['index']=w['row']*w['N']+w['col']
            return dict(status='sat',op=op,**w)
        if result!=z.unsat:
            return dict(status='unknown',reason=s.reason_unknown())
        s.pop()
    return dict(status='unsat')
