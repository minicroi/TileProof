"""Per-task snapshots. No headers, credentials, or automatic disk logging."""
import copy
import json
import os
import time
from contextlib import contextmanager


class Trace:
    def __init__(self):
        self.start = time.perf_counter()
        self.events = []

    def add(self, title, **fields):
        event = dict(title=title, details=copy.deepcopy(fields))
        self.events.append(event)
        return event

    @contextmanager
    def request(self, payload, number):
        event = self.add(f"模型请求 #{number}", 请求体=payload)
        event["model_call"] = True
        start = time.perf_counter()
        try:
            yield event["details"]
        except Exception as exc:
            event["details"]["异常"] = str(exc)[:500]
            event["warning"] = True
            raise
        finally:
            event["ms"] = round(1000*(time.perf_counter()-start))

    def export(self):
        calls = [e["details"] for e in self.events if e.get("model_call")]
        info = dict(events=self.events, calls=len(calls), ms=round(1000*(time.perf_counter()-self.start)))
        usage = [c.get("用量", {}) for c in calls]
        if all(isinstance(u.get(k),int) for u in usage for k in ("prompt_tokens","completion_tokens")):
            p = sum(u["prompt_tokens"] for u in usage)
            c = sum(u["completion_tokens"] for u in usage)
            info.update(input=p,output=c)
            if (calls and os.getenv("DEVPILOT_URL")=="https://api.deepseek.com/chat/completions"
                    and calls[0]["请求体"]["model"]=="deepseek-flash"):
                info["estimate"] = (2*p+8*c)/1_000_000
        key=os.getenv("DEVPILOT_KEY")
        if key:
            def clean(x):
                if isinstance(x,str): return x.replace(key,"[已隐藏]")
                if isinstance(x,list): return [clean(v) for v in x]
                if isinstance(x,dict): return {clean(k):clean(v) for k,v in x.items()}
                return x
            return clean(info)
        return info
