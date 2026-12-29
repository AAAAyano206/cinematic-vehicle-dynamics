"""Offline attribution. Unit of resampling is one environment with three correlated parents."""
from grammar import *

def inspect0():
    lock=read(RESULT/'grammar.json')
    assert lock['code']==sha(HERE/'grammar.py')
    assert len(lock['active'])==len(lock['random'])==24
    assert len({digest(d['model'])for d in lock['active']+lock['random']})==len(lock['cache'])
    old=read(RESULT/'causal.json')['cache']
    ms,_,_=start_programs()
    def verify_losses(records,cache):
        for item in records:
            measured=cache[digest(item['model'])]
            expected=[]
            for m in ms:
                direct=old[digest(m)]
                expected.append([choose(direct[0],t)['cost']for t in (measured,direct)])
            assert item['costs']==expected
    verify_losses(lock['active']+lock['random'],lock['cache'])
    # Rebuild syntax and thresholds without querying the simulator.
    a0=None;b0=None
    for i,log in enumerate(lock['logs']):
        n=(i+1)*8
        actual=log['methods']
        for name,ds,history in [('learn',lock['active'][:n],a0),('random',lock['random'][:n],b0),
                                ('cut',lock['active'][:n],None),('reset',lock['active'][n-8:n],None)]:
            assert fit(ds,history)==actual[name]
        a0=actual['learn'];b0=actual['random']
    used={digest(e['z'])for g in lock['logs']for e in g['pool']}
    results=[]
    for i in (1,2):
        d=read(RESULT/f'measure-{i}.json')
        assert d['parent']==sha(RESULT/'grammar.json')
        verify_losses(d['records'],d['cache'])
        for e in d['records']:
            h=digest(e['z']);assert h not in used;used.add(h)
        X,R=arrays(d['records'])
        assert X.shape==(72,8)
        for g,log in enumerate(lock['logs'],1):
            for name,m in log['methods'].items():
                idx=prediction(m['rule'],X)
                r=d['metrics'][name+str(g)]
                assert idx.tolist()==r['actions']
                assert np.array_equal(np.array(r['environments']),R[np.arange(72),idx].reshape(24,3).mean(1))
        rng=np.random.default_rng(7700+i)
        # Preserve the eight environments for each measurement batch in each bootstrap sample.
        draws=np.column_stack([rng.choice(np.arange(b,24,3),size=(10000,8)) for b in range(3)])
        metrics=d['metrics']
        baseline=np.array(metrics['learn3']['environments'])
        out={}
        for tag in ('cut3','reset3','random3','original','time','parent','learn2'):
            gap=baseline-np.array(metrics[tag]['environments'])
            lo,hi=np.quantile(gap[draws].mean(1),[.025,.975])
            out[tag]=dict(mean=float(gap.mean()),lo=float(lo),hi=float(hi),
                          better=int(sum(gap<0)),same=int(sum(gap==0)),worse=int(sum(gap>0)))
        results.append(out)
    return results

if __name__=='__main__':
    results=inspect0()
    for i,row in enumerate(results,1):
        print(i)
        for name,v in row.items():print(name,'%.4f [%.4f, %.4f]'%(v['mean'],v['lo'],v['hi']),v['better'],v['same'],v['worse'])
