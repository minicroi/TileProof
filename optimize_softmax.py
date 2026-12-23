"""DevPilot Softmax. Default replay is local, offline and free."""
import argparse
import getpass
import json
import os
from datetime import datetime
from pathlib import Path
from kernel_lab.softmax.link import GPU
from kernel_lab.softmax.driver import experiment
from kernel_lab.softmax.replay import read, audit, export, ROOT

def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('audit','gpu','live','final','retest'),nargs='?',default='audit')
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    if args.mode=='audit':
        from kernel_lab.softmax.analysis import summarize
        export()
        summarize(args.out or ROOT/'final_run')
        return
    out=args.out or ROOT/(args.mode+'-'+datetime.now().strftime('%Y%m%d-%H%M%S'))
    if out.exists():raise SystemExit('已有实验记录，停止以避免覆盖')
    print('请核实 AutoDL SSH 指纹。SSH 密码和 DeepSeek Key 均不存盘。')
    gpu=GPU(input('请粘贴 SSH 登录指令（ssh -p ... root@...）：').strip())
    print(gpu.info,flush=True)
    try:
        if args.mode=='retest':
            from kernel_lab.softmax.final import generalize
            out.mkdir()
            study=ROOT/'final_run'
            r=read(study/'search')
            audit(r)
            for i,h in enumerate([r['holdout'],json.loads((study/'repair.json').read_text())['gpu']]):
                g=gpu(**h['request'])
                (out/f'check-{i}.json').write_text(json.dumps(g,indent=2))
            generalize(gpu,out,json.loads((study/'frozen.json').read_text())['plans'])
            return
        if args.mode=='gpu':
            r=read()
            audit(r)
            out.mkdir()
            checks=[r['baseline']]+[h['gpu'] for i in range(4) for a in r['log']
                                     for h in [r['log'][a][i]] if 'gpu' in h]+[r['holdout']]
            for i,old in enumerate(checks):
                result=gpu(**old['request'])
                (out/f'{i:02}.json').write_text(json.dumps(dict(device=gpu.info,result=result),indent=2))
                print(i,result['status'],result.get('median'))
            return
        key=getpass.getpass('本机 DeepSeek Key（隐藏输入，两组各 4 次，final 另 1 次反例修复）：').strip()
        if not key:raise SystemExit()
        os.environ.update(DEVPILOT_URL='https://api.deepseek.com/chat/completions',DEVPILOT_MODEL='deepseek-flash',DEVPILOT_KEY=key)
        import core
        if args.mode=='final':
            from kernel_lab.softmax.final import run
            run(gpu,out,core.request_turn)
            from kernel_lab.softmax.analysis import summarize
            summarize(out)
        else:experiment(gpu,out,core.request_turn)
    finally:gpu.close()

if __name__=='__main__':main()
