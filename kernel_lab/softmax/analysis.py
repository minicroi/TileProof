"""Recompute statistics from saved GPU measurements, no live API or CUDA."""
import csv,hashlib,itertools,json,statistics
from collections import Counter
from .replay import ROOT,read,audit,export,verify_report
from .space import dynamic,smt,BASE,OPTIONS,source
from .driver import compare

def table(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def readfile(f):
    return json.loads(f.read_text())

def validate_witness(p,w):
    assert w['status']=='sat'
    m,n,i,j=w['M'],w['N'],w['row'],w['col']
    assert 1<=m<=65536 and 1<=n<=128 and 0<=w['pid']*p['rows']<m and 0<=w['lane']<p['rows']
    assert i==w['pid']*p['rows']+w['lane'] and 0<=j<128
    assert i*n+j==w['index'] and (i>=m or j>=n)
    mask=p[w['op']]
    assert {'all':True,'rows':i<m,'cols':j<n,'both':i<m and j<n}[mask]

def summarize(folder=ROOT/'final_run'):
    cfg=readfile(folder/'config.json')
    for name,digest in cfg['source_sha256'].items():
        assert any(p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()==digest for p in (ROOT/name,ROOT/'snapshot'/name)),name
    old=read()
    new=read(folder/'search')
    assert new['grid']==cfg['schedule']
    export(folder/'search')
    summary=[]
    paired=[]
    for study,r in [('first',old),('final',new)]:
        audit(r)
        for arm,events in r['log'].items():
            for i,h in enumerate(events):
                if 'plan' not in h:continue
                plan=h['plan']
                d=dynamic(plan)
                z=smt(plan)
                if z['status']=='sat':validate_witness(plan,z)
                paired.append(dict(study=study,arm=arm,turn=i+1,concrete=bool(d),solver=z['status'],witness=json.dumps(z)))
            c=Counter(h['status'] for h in events)
            m=r['holdout']['median']
            t=r['traces'][arm]
            summary.append(dict(study=study,arm=arm,proposals=len(events),calls=t['calls'],wall_s=round(sum(h['elapsed'] for h in events),4),
                invalid=sum(c[k] for k in ('invalid','rejected_smt','rejected_concrete','error','mismatch')),
                concrete=c['rejected_concrete'],smt_reject=c['rejected_smt'],mismatch=c['mismatch'],
                duplicate=c['duplicate'],flat_or_slower=c['not_improved'],accepted=c['accepted'],base_us=m['base'],us=m[arm],speedup=m['base']/m[arm]))
    table(folder/'comparison.csv',summary)
    table(folder/'paired.csv',paired)
    for row in summary:print(row)
    counts=Counter()
    for rows,load,store in itertools.product(OPTIONS['rows'],OPTIONS['load'],OPTIONS['store']):
        p=dict(BASE,rows=rows,load=load,store=store)
        w=smt(p)
        if w['status']=='sat':validate_witness(p,w)
        counts[bool(dynamic(p)),w['status']]+=1
    print('predicate space',counts)
    table(folder/'mask_coverage.csv',[dict(dynamic_reject=d,solver=status,combinations=n) for (d,status),n in counts.items()])
    repair=readfile(folder/'repair.json')
    assert repair['original']==old['log']['dynamic'][1]
    validate_witness(repair['original']['plan'],repair['witness'])
    model=repair['trace']['events'][0]['details']
    assert json.loads(model['请求体']['messages'][1]['content'])['solver_counterexample']==repair['witness']
    if repair.get('plan'):
        assert json.loads(model['模型原文'])['patch']==repair['plan']
        assert source(repair['plan'])==repair['source']
        assert smt(repair['plan'])['status']==repair['smt']['status']
    if repair['status']=='ok':
        g=repair['gpu']
        verify_report(g)
        assert g['request']['plans']['repair']==repair['plan']
        assert compare(g['us']['repair'],g['us']['previous'])==repair['decision']
    proof=folder/'repair'
    proof.mkdir(exist_ok=True)
    (proof/'before.py.txt').write_text(repair['original']['source'])
    if repair.get('source'):
        (proof/'after.py.txt').write_text(repair['source'])
        (proof/'repair.diff').write_text(repair['diff'])
        (proof/'launch.json').write_text(json.dumps(dict(before=repair['original']['plan'],after=repair['plan']),indent=2))
    print('repair',repair['status'],repair.get('gpu',{}).get('median'))
    frozen=readfile(folder/'frozen.json')
    assert frozen['plans']==dict(base=BASE,**new['best'],**{'old_'+k:v for k,v in old['best'].items()})
    rows=[]
    for i,case in enumerate(cfg['cases']):
        g=readfile(folder/f'case-{i:02}.json')
        req=g['request']
        assert req['case']==case and req['seed']==cfg['shape_seed_start']+i
        assert g['status'] in ('ok','mismatch')
        aliases=dict(frozen['aliases'],torch='torch')
        assert set(g['us'])|set(g['failed'])==set(aliases.values())
        for name,k in aliases.items():
            if name!='torch':assert frozen['plans'][name]==req['plans'][k]
            check=next(t for t in g['tests'] if t['key']==k)
            assert [check['m'],check['n']]==case[:2]
            m=g['median'].get(k)
            if m is not None:assert len(g['us'][k])==5 and statistics.median(g['us'][k])==m
            ratio=g['median']['base']/m if m and 'base' in g['median'] else None
            rows.append(dict(M=case[0],N=case[1],input=case[2],arm=name,measured_as=k,
                passed=k not in g['failed'],max_abs=check['max_abs'],us=m,speedup=ratio))
    table(folder/'generalization.csv',rows)
    for arm in aliases:
        data=[r for r in rows if r['arm']==arm and r['speedup']]
        ratios=[r['speedup'] for r in data]
        if ratios:print(arm,len(data),sum(v>1 for v in ratios),sum(v==1 for v in ratios),min(ratios),statistics.median(ratios),max(ratios),max(r['max_abs'] for r in data))
    stats=[]
    for arm in aliases:
        by_arm=[x for x in rows if x['arm']==arm]
        ratios=[x['speedup'] for x in by_arm if x['speedup'] is not None]
        slow=[x for x in by_arm if x['speedup'] is not None and x['speedup']<1]
        stats.append(dict(arm=arm,passed=sum(x['passed'] for x in by_arm),total=len(by_arm),
            faster=sum(v>1 for v in ratios),equal=sum(v==1 for v in ratios),slower=len(slow),
            median_ratio=statistics.median(ratios) if ratios else None,
            cross_shape_regression=bool(slow or len(ratios)!=len(by_arm))))
    table(folder/'summary.csv',stats)
    # Export every diff with launch metadata, even when only warps change.
    patches=folder/'search'/'patches'
    patches.mkdir(exist_ok=True)
    for name,hist in new['log'].items():
        for h in hist:
            stem=patches/(name+'-'+str(h['turn']))
            if 'diff' in h:
                stem.with_suffix('.diff').write_text(h['diff'])
                stem.with_suffix('.json').write_text(json.dumps({k:h[k] for k in ('incumbent','plan','retained','status')},indent=2))
    return rows
