from ask import *
import ask
counts=[]

def step(p,s,y,terms):
    X,w,e=refit(p,s,y,terms)
    J=[]
    for i,(c,b) in enumerate(terms):
        a=-w[i+2]*(1-X[:,i+2]**2)/b
        J.extend([a,a*(p-c)/b])
    J=np.column_stack(J)
    Q=np.linalg.qr(X)[0]
    return np.linalg.lstsq(J-Q@(Q.T@J),e,rcond=1e-9)[0].reshape(-1,2)

def improve(parent,p,s,y,alpha,rng):
    choices=[]
    log=[]
    for n in range(1,len(parent['terms'])+1):
        for sub in itertools.combinations(parent['terms'],n):
            for factor in alpha*np.exp(rng.uniform(-.65,.35,6)):
                terms=np.array(sub)
                _,coef,res=refit(p,s,y,terms)
                err=float(np.linalg.norm(res))
                trace=[err]
                for j in range(6):
                    new=terms+step(p,s,y,terms)*(factor if j==0 else 1.)
                    if np.any(new[:,1]<1e-5):
                        trace.append(None)
                        break
                    _,w,e=refit(p,s,y,new)
                    value=float(np.linalg.norm(e))
                    trace.append(value)
                    if value>=err:break
                    terms,coef,err=new,w,value
                choices.append((err,float(factor),dict(parent,terms=terms.tolist(),weights=coef.tolist())))
                log.append(dict(n=n,path=trace))
    counts.append(log)
    return sorted(choices,key=lambda a:a[0])[:6]

if __name__=='__main__':
    assert not (O/'short.json').exists()
    start=time.monotonic()
    prevlock=read(O/'lock.json')
    row=prevlock['rows']['21']
    sizes={k:len(m['terms'])for k,m in row['programs'].items()}
    n=sizes[row['deployed']['prior']]
    shorter=min(sizes.values())<n
    chose=any(sizes[t['selected']]<n for t in row['runs'])
    fallback=any(t['arm']=='learn' and t['selected']==t['parent'] for t in row['runs'])
    assert shorter and not chose and fallback
    ask.rewrite=improve
    ask.ask=lambda x:prevlock['policy']
    result,_=ask.train()
    write(O/'short.json',dict(rows={'21':result},logs=counts,parent=sha(O/'lock.json'),
          code=sha(P/'shorten.py'),seconds=time.monotonic()-start))
    print(read(O/'short.json')['seconds'],[sum(len(l['path'])-1 for l in log) for log in counts])
    for k,v in result['deployed'].items():print(k,len(result['programs'][v]['terms']),result['cost'][v])
