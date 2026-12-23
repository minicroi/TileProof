"""Render a self-contained, offline review from the recorded DevPilot trace."""
from html import escape
from pathlib import Path
import json
from kernel_lab.softmax.replay import review


def render():
    summary, trace = review(final=True)
    page = ["""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>TileProof · Softmax</title>
<style>
body{max-width:920px;margin:6vh auto;padding:0 5%;background:#f6f8fa;color:#172f40;font:16px/1.65 system-ui}
small,h3{color:#006c68}h1{line-height:1.2}details{border:1px solid #d7e0e7;border-radius:8px;margin:12px 0;background:white;padding:14px}
summary{cursor:pointer;font-weight:600}pre{background:#eff4f6;padding:14px;white-space:pre-wrap;overflow-wrap:anywhere}
.warn{border-left:4px solid #bf6824}</style>
<small>TILEPROOF / RTX 3080 Ti</small><h1>Softmax 优化记录</h1>""", '<p>'+escape(summary).replace('\n','<br>')+'</p>']
    for e in trace['events']:
        style='warn' if e.get('warning') else ''
        page.append(f'<details class="{style}"><summary>{escape(e["title"])}</summary>')
        for k,v in e['details'].items():
            text=v if isinstance(v,str) else json.dumps(v,indent=2,ensure_ascii=False)
            page.append(f'<h3>{escape(k)}</h3><pre>{escape(text)}</pre>')
        page.append('</details>')
    return '\n'.join(page)+'</html>'

if __name__=='__main__':
    Path('replay.html').write_text(render(),encoding='utf8')
    print('Open replay.html in a browser.')
