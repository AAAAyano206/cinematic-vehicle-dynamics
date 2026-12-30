"""Paired, forward-only GPU diagnostic. One seed per process."""
import sys,time,json,hashlib
from pathlib import Path
import torch as t
from torch import nn
def main(seed):
    start=time.monotonic()
    t.set_num_threads(1)
    t.use_deterministic_algorithms(True)
    t.backends.cuda.matmul.allow_tf32=False
    raw=Path('train.json').read_bytes()
    data=json.loads(raw)
    def xy(records):
        x=t.tensor([r['x'] for r in records],device='cuda',dtype=t.float32).flatten(0,1)
        y=t.tensor([r['costs'] for r in records],device='cuda',dtype=t.float64).flatten(0,1).log()
        return x,(y-y.amin(1,keepdim=True)).float()
    X,Y=xy(data)
    mu=X[:24].mean(0)
    sd=X[:24].std(0).clamp_min(1e-5)
    X=((X-mu)/sd).clamp(-10,10)
    rows=[]
    for arm in ['inherit','scratch','reset']:
        for g in (1,2):
            if arm!='inherit' or g==1:
                t.manual_seed(seed)
                model=nn.Sequential(nn.Linear(8,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,2)).cuda()
            opt=t.optim.AdamW(model.parameters(),lr=.003)
            s=slice((g-1)*24 if arm=='reset' else 0,24*g)
            for _ in range(240):
                opt.zero_grad()
                pred=model(X[s])
                loss=nn.functional.smooth_l1_loss(pred,Y[s])
                loss.backward()
                opt.step()
            with t.no_grad():
                test=slice(24*g,24*(g+1))
                acts=model(X[test]).argmin(1)
                errors=Y[test].gather(1,acts[:,None]).flatten()
                assert t.isfinite(errors).all() and t.isfinite(loss)
                rows.append(dict(arm=arm,g=g,actions=acts.tolist(),loss=errors.tolist(),
                      average=errors.mean().item(),worst=errors.max().item(),
                      weights=hashlib.sha256(b''.join(p.cpu().numpy().tobytes() for p in model.parameters())).hexdigest()))
    assert rows[0]['weights']==rows[2]['weights']==rows[4]['weights']
    print(json.dumps(dict(seed=seed,device=t.cuda.get_device_name(0),torch=t.__version__,steps=1440,
        code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),data=hashlib.sha256(raw).hexdigest(),
        seconds=time.monotonic()-start,rows=rows)))
if __name__=='__main__':main(int(sys.argv[1]))
