import json, tempfile, unittest
from pathlib import Path
from kernel_lab.softmax.driver import experiment, compare, screen
from kernel_lab.softmax.space import BASE,source,validate,smt,dynamic


class TestSoftmax(unittest.TestCase):
    def test_template(self):
        for rows in (1,2,4,8,16,32):
            p=dict(BASE,rows=rows)
            compile(source(p),'trial','exec')
            self.assertIsNone(dynamic(p))
            self.assertEqual(smt(p)['status'],'unsat')
        with self.assertRaises(ValueError):source(dict(BASE,load='tl.load(X)'))

    def test_witness(self):
        for op in ('load','store'):
            for mask in ('rows','cols','all'):
                p=dict(BASE,rows=4,**{op:mask})
                w=smt(p)
                self.assertEqual(w['op'],op)
                self.assertTrue(w['row']>=w['M'] or w['col']>=w['N'])
                self.assertTrue(dynamic(p))
                self.assertEqual(screen(p,'smt')['status'],'rejected_smt')
                self.assertEqual(screen(p,'dynamic')['status'],'rejected_concrete')
        self.assertEqual(smt(dict(BASE,load='cols'))['status'],'unsat')

    def test_speed(self):
        self.assertFalse(compare([101]*5,[100]*5)['accept'])
        self.assertFalse(compare([99]*5,[100]*5)['accept'])
        self.assertFalse(compare([90,90,90,120,120],[80,80,100,100,100])['accept'])
        self.assertTrue(compare([70]*5,[100]*5)['accept'])

    def test_rollback(self):
        # A deterministic policy test, never used as experimental evidence.
        class GPU:
            info={}
            def __call__(self,plans,seed,**kw):
                cand=plans.get('candidate',BASE)
                if cand['pad']=='zero':return dict(status='mismatch')
                return dict(status='ok',median={},us=dict(incumbent=[100]*5,candidate=[70 if cand['rows']==4 else 110]*5))
        def mock(messages,steps,trace,i):
            edits=[dict(rows=4,load='cols'),dict(rows=4),dict(rows=2,pad='zero'),dict(rows=8)]
            return json.dumps(dict(patch=dict(BASE,**edits[i-1]))),False
        with tempfile.TemporaryDirectory() as d:
            record=experiment(GPU(),Path(d)/'run',mock)
            self.assertEqual(record['best']['smt'],dict(BASE,rows=4))
            self.assertEqual([h['status'] for h in record['log']['smt']],['rejected_smt','accepted','mismatch','not_improved'])

    def test_trace(self):
        from kernel_lab.softmax.replay import audit,read
        data=read()
        self.assertEqual(len(audit(data)),12)
        data['log']['dynamic'][1]['retained']=BASE
        with self.assertRaises(AssertionError):audit(data)

    def test_final_replay(self):
        from kernel_lab.softmax.replay import ROOT,read,audit,review
        r=read(ROOT/'final_run'/'search')
        self.assertEqual(len(audit(r)),12)
        self.assertEqual(r['grid'][3],r['best']['smt'])
        self.assertEqual(review(True)[1]['calls'],9)

    def test_real_repair(self):
        from kernel_lab.softmax.replay import ROOT
        from kernel_lab.softmax.analysis import validate_witness
        r=json.loads((ROOT/'final_run'/'repair.json').read_text())
        validate_witness(r['original']['plan'],r['witness'])
        self.assertEqual(smt(r['plan'])['status'],'unsat')
        self.assertEqual(r['status'],'ok')
        self.assertFalse(r['decision']['accept'])
