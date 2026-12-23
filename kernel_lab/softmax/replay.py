"""Replay the recorded choices, recheck all safety/acceptance decisions without API calls."""
import csv, json, statistics
from pathlib import Path
from .space import BASE, source, smt, dynamic, TESTS
from .driver import compare, screen, GRID

ROOT=Path(__file__).resolve().parent
NAMES={'grid':'固定代码调参','dynamic':'动态检查 Agent','smt':'SMT + 动态检查 Agent'}
LABEL={'accepted':'保留','not_improved':'未达加速门槛','rejected_concrete':'具体输入越界','rejected_smt':'SMT 拒绝','duplicate':'重复','mismatch':'数值不符','error':'运行错误','invalid':'协议错误'}


def verify_report(g):
    assert g['status']=='ok'
    q=g['request']
    for key,values in g['us'].items():
        assert len(values)==q['rounds'] and all(v>0 for v in values)
        assert statistics.median(values)==g['median'][key]
        assert [(t['m'],t['n'],t['shift']) for t in g['tests'] if t['key']==key]==TESTS
    assert set(g['us'])==set(q['plans'])|({'torch'} if q['eager'] else set())


def audit(record):
    verify_report(record['baseline'])
    verify_report(record['holdout'])
    rows=[]
    for arm,events in record['log'].items():
        best=BASE
        models=record['traces'][arm]
        assert len(events)==4 and models['calls']==(0 if arm=='grid' else 4)
        for i,h in enumerate(events):
            p=h['plan']
            assert h['incumbent']==best and source(p)==h['source']
            if arm=='grid':assert p==record.get('grid',GRID)[i]
            else:
                model=models['events'][i]['details']
                ctx=json.loads(model['请求体']['messages'][1]['content'])
                assert json.loads(model['模型原文'])['patch']==p
                assert ctx['incumbent']==best and ctx['source']==source(best)
                assert len(ctx['past'])==i
                for past,orig in zip(ctx['past'],events[:i]):
                    assert past['status']==orig['status'] and past['plan']==orig['plan']
                    assert past.get('median')==orig.get('gpu',{}).get('median')
                    for field in ('counterexample','smt','decision'):
                        assert past.get(field)==orig.get(field)
            cross=smt(p)
            gate=screen(p,arm)
            us={}
            if h['status']=='duplicate':
                assert p==BASE or p in [prev.get('plan') for prev in events[:i]]
                assert 'gpu' not in h
            elif gate['status']=='ready' and h['status'] in ('error','mismatch'):
                assert h['gpu']['status']==h['status']
            elif gate['status']=='ready':
                g=h['gpu']
                assert g['request']['plans']=={'candidate':p,'incumbent':best}
                verify_report(g)
                decision=compare(g['us']['candidate'],g['us']['incumbent'])
                assert decision==h['decision']
                assert h['status']==('accepted' if decision['accept'] else 'not_improved')
                if decision['accept']:best=p
                us=g['median']
            else:
                assert gate['status']==h['status'] and 'gpu' not in h
                assert gate.get('counterexample')==h.get('counterexample')
                assert cross['status']=='sat'
            assert best==h['retained']
            rows.append(dict(arm=arm,round=i+1,**p,status=h['status'],before_us=us.get('incumbent'),
                             proposed_us=us.get('candidate'),retained_us=us.get('candidate') if h['status']=='accepted' else us.get('incumbent'),
                             offline_smt=json.dumps(cross),elapsed=h['elapsed']))
        assert record['best'][arm]==best==record['holdout']['request']['plans'][arm]
    return rows


def read(folder=ROOT/'live'):
    return json.loads((folder/'run.json').read_text())


def export(folder=ROOT/'live'):
    r=read(folder)
    rows=audit(r)
    with (folder/'rounds.csv').open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)
    (folder/'baseline.py').write_text(source(BASE))
    for arm,p in r['best'].items():
        assert (folder/(arm+'.py')).read_text()==source(p)
    with (folder/'holdout.csv').open('w',newline='') as f:
        w=csv.writer(f)
        data=r['holdout']['us']
        w.writerow(['round']+list(data))
        for i,v in enumerate(zip(*data.values())):w.writerow([i+1,*v])
    print('All 12 decisions replayed.',r['holdout']['median'])
    print([x['offline_smt'] for x in rows if x['status']=='rejected_concrete'])


def review(final=False):
    folder=ROOT/'final_run'
    r=read(folder/'search') if final else read()
    t=r['traces']
    med=r['holdout']['median']
    events=[dict(title='初始 Triton 实现和测试环境',details=dict(source=source(BASE),**r['baseline'],device=r['device']))]
    for name,title in NAMES.items():
        for i,h in enumerate(r['log'][name]):
            fields=dict(h)
            if name!='grid':
                fields.update(t[name]['events'][i]['details'])
            if final and name=='grid':title='分块与 warps 搜索'
            events.append(dict(title=f"{title} · 第 {i+1} 轮 · {LABEL[h['status']]}",details=fields,warning=h['status'].startswith('rejected')))
    events.append(dict(title='独立复测 · 新输入，11 轮',details=r['holdout']))
    trace={k:sum(v[k] for v in t.values()) for k in ('calls','input','output')}
    trace.update(events=events,ms=round(1000*sum(h['elapsed'] for seq in r['log'].values() for h in seq)))
    answer='Softmax 历史实验回放 · 本次不调用模型。RTX 3080 Ti，32771 × 127，FP32。\n'
    answer+='独立复测中位数（μs）  '+'  ·  '.join(f"{k} {v:.3f}" for k,v in med.items())
    answer+='\n两组 Agent 的中位数相同。SMT 仅检查限定索引模型中的行列越界。展开追踪查看候选补丁和保留决定。'
    if final:
        # Preserve the main comparison budget and label the independent continuation.
        repair=json.loads((folder/'repair.json').read_text())
        events.append(dict(title='单独续跑 · 上轮越界写入与 Z3 反例',details=dict(origin=repair['origin'],original=repair['original'],witness=repair['witness'])))
        events.append(dict(title='模型修复与配对复测 · 未替换历史最优',details={**repair['trace']['events'][0]['details'],**{k:repair[k] for k in ('diff','plan','smt','gpu','decision')}}))
        events.append(dict(title='冻结候选 · 24 组泛化结果',details=dict(summary=(folder/'summary.csv').read_text(),cases=(folder/'generalization.csv').read_text())))
        for k in ('calls','input','output'):trace[k]+=repair['trace'][k]
        trace['ms']+=repair['trace']['ms']
        answer+='\n对照共 8 次请求，续跑修复 1 次。两组 Agent 在 24 组泛化测试中均有 2 组变慢。计时统计为各轮搜索与修复模型请求耗时，不含泛化测试。'
    return answer,trace


if __name__=='__main__':export()
