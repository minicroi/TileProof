"""DevPilot model adapter for the Softmax search controller."""
import json
import os
from urllib.request import Request, urlopen

MODEL = os.getenv("DEVPILOT_MODEL","")

def request_turn(messages,steps,trace,number,greeting=False):
    headers={"Content-Type":"application/json"}
    if os.getenv("DEVPILOT_KEY"): headers["Authorization"]="Bearer "+os.environ["DEVPILOT_KEY"]
    payload=dict(model=MODEL,messages=messages,stream=False)
    if os.getenv("DEVPILOT_URL") == "https://api.deepseek.com/chat/completions":
        payload.update(thinking={"type":"disabled"}, max_tokens=128 if greeting else 4096)
        if not greeting:
            payload["response_format"]={"type":"json_object"}
    req=Request(os.environ["DEVPILOT_URL"],json.dumps(payload).encode(),headers)
    with trace.request(payload,number) as record, urlopen(req,timeout=75) as res:
        reply=json.load(res)
        usage=reply.get("usage") or {}
        if usage:
            steps.append(f"输入 {usage.get('prompt_tokens','?')} / 输出 {usage.get('completion_tokens','?')} tokens")
        choice=reply["choices"][0]
        record.update(用量=usage,模型原文=choice["message"].get("content"),结束原因=choice.get("finish_reason"))
        return choice["message"]["content"],choice.get("finish_reason")=="length"
