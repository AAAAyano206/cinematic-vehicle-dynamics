"""Post-selection diagnostic. No labels, updates, model ranking or new blind systems."""
from search import *
def main():
    rows=read(D/'results/local.json')['rows']
    outputs=[]
    for j,(r,(row,xtrain,*unused))in enumerate(zip(rows,cases())):
        x=np.unique(np.vstack([l['probe'] for l in r['logs'].values()]),axis=0)
        p=program(row,'first')
        for k in ['start','learn1','learn2','learn3']:
            if k!='start':
                l=r['logs'][k]
                assert digest(p)==l['parent']
                if l['selected'] is not None:
                    t=l['trials'][l['selected']]
                    # The recorded threshold is in SI units. Recover exact floating-point
                    # constant from parent rollout to avoid round-trip drift.
                    from local import scoped
                    v=scoped(p,t['stage'],t['term'],t['factor'],xtrain[3::4])
                    assert v*10==t['threshold_mps']
            assert digest(p)==r['models'][k]
            a,rate,clips=test(p,x)
            i=rate.argmax()
            outputs.append(dict(package=j,model=k,points=len(x),bad=clips,
                                above8=int((rate>8).sum()),peak=float(rate[i]),witness=x[i].tolist()))
    for k in ['start','learn1','learn2','learn3']:
        z=[l for l in outputs if l['model']==k]
        print(k, [sum(l[a]for l in z) for a in ('points','bad','above8')],max(l['peak']for l in z))
    return outputs
if __name__=='__main__':execute(main,'witness')
