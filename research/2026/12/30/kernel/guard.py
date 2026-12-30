"""Preserve the parent unless a controlled readout survives independent development repeats."""
from pulse import fixture,D,s,g
import time,numpy as np,json
def run():
    t=time.monotonic()
    src=D/'results/echoid-test.json'
    raw=json.loads(src.read_text())
    rng=np.random.default_rng(711893)
    train=rng.uniform([.7,.7,.05],[1.3,1.3,.96],(24,3))
    test=rng.uniform([.64,.64,.03],[1.36,1.36,.97],(96,3))
    assert not set(map(tuple,train))&set(map(tuple,test))
    def compare(target,model,new,x,hz):
        def simulate(m):return g.lab.integrate(m,x,hz)[0]
        ref=simulate(target)
        a,b=[s._scores(simulate(m),ref) for m in (model,new)]
        return dict(previous=float(a[:,2].mean()),after=float(b[:,2].mean()),
                    harmed=int((b>a).any(1).sum()),improved=int((b<a).any(1).sum()))
    result={}
    for name,target in raw['targets'].items():
        m=raw['records'][name][-1]['winner']
        diff=fixture(target,m['d'],4800,1)-fixture(target,m['d'],4800,-1)
        fitted=dict(m,off=diff/(2*m['force'][-1]))
        training=[compare(target,m,fitted,train,h) for h in (4800,9600)]
        accepted=all(a['harmed']==0 and a['after']<a['previous'] for a in training)
        result[name]=dict(training=training,accepted=accepted,proposal=fitted)
    for name,record in result.items():
        m=raw['records'][name][-1]['winner']
        for key in ['raw','guard']:
            model=record['proposal'] if key=='raw' or record['accepted'] else m
            record[key]=[compare(raw['targets'][name],m,model,test,h)for h in (4800,9600)]
        print(name,record['accepted'],[v['harmed']for v in record['raw']],[v['harmed']for v in record['guard']],record['guard'][0]['after'])
    return dict(source=g.sha(src),code=g.sha(D/'guard.py'),fixture=g.sha(D/'pulse.py'),seconds=time.monotonic()-t,results=result)
if __name__=='__main__':
    dest=D/'results/guard.json'
    assert not dest.exists()
    dest.write_text(json.dumps(run(),indent=1,allow_nan=False)+'\n')
