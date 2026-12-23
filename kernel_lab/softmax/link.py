"""One interactive OpenSSH connection. No password/key ever written to the server."""
import base64,json,subprocess,shlex,re,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent

class GPU:
    def __init__(self,endpoint):
        parts=shlex.split(endpoint)
        if len(parts)!=4 or parts[0]!='ssh' or parts[1]!='-p' or not parts[2].isdigit() or not re.fullmatch(r'root@[A-Za-z0-9.-]+',parts[3]):
            raise ValueError("请输入控制台完整 ssh -p 端口 root@域名 指令")
        blobs=[base64.b64encode((ROOT/f).read_bytes()).decode() for f in ('space.py','worker.py')]
        command='''set -e; cd "$(mktemp -d /tmp/devpilot.XXXXXXXX)"; '''+''.join(
            f'echo {s} | base64 -d > {n}; ' for s,n in zip(blobs,['space.py','worker.py']))+'''exec /root/miniconda3/bin/python -u worker.py'''
        self.proc=subprocess.Popen(['ssh','-T','-o','ConnectTimeout=20','-o','ServerAliveInterval=20','-o','ForwardAgent=no','-o','ClearAllForwardings=yes','-o','NumberOfPasswordPrompts=2',*parts[1:],command],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        self.info=self.read()

    def read(self):
        for line in self.proc.stdout:
            if line.startswith('DPRESULT '):return json.loads(line[9:])
        raise RuntimeError('GPU worker disconnected. Check SSH login and Python path.')

    def __call__(self,plans,seed,rounds=5,eager=False,case=None):
        req=dict(plans=plans,seed=seed,rounds=rounds,eager=eager)
        if case is not None:req["case"]=case
        print(json.dumps(req),file=self.proc.stdin,flush=True)
        return dict(request=req,**self.read())

    def close(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=20)
