"""Observed event signatures, adaptive nearest-neighbour distances, matched ablation."""
import numpy as np

def events(a):
    q=a['q'];v=a['v']
    c=q>0
    enters=c[:,1:]&~c[:,:-1]
    leaves=~c[:,1:]&c[:,:-1]
    up=c&(v<0)
    ret=(~c)&(v>0)
    def first(x):return np.where(x.any(1),x.argmax(1),len(x[0]))/4800.
    return np.column_stack([enters.sum(1),leaves.sum(1),first(up),first(leaves),
        first(ret[:,1:]),first(enters&(np.cumsum(enters,1)>1)),c[:,-1],np.sign(v[:,-1]),
        up.mean(1),ret.mean(1),v[:,-1],v[:,-96:].mean(1),q[:,-1],np.max(q,1)])

def score(y,pred):
    return int(4*sum(~y&pred)+sum(y&~pred))

def vector(x,code):
    if code is None:return x[:,:45]
    w,i,j=code
    return np.column_stack([x*np.sqrt(w),x[:,i]*x[:,j]])

def nearest(a,b,loo=False):
    d=np.sum((a[:,None,:]-b[None,:,:])**2,2)
    if loo:np.fill_diagonal(d,np.inf)
    return d.argmin(1)

def propose(x,y,parent):
    p=vector(x,parent)
    guess=y[nearest(p,p,True)]
    # Contrast misclassified observations to their nearest opposite-label neighbours.
    weight=1+3*(guess!=y)
    delta=abs(np.average(x[y],axis=0,weights=weight[y])-np.average(x[~y],axis=0,weights=weight[~y])) if y.any() and (~y).any() else x.std(0)
    ix=np.argsort(-delta,kind='stable')
    choices=[]
    for r in range(6):
        i=int(ix[r])
        interaction=x*x[:,i,None]
        target=(y.astype(float)-guess.astype(float))
        contrast=abs((target-target.mean())@interaction)
        contrast[i]=-1
        j=int(contrast.argmax()) if contrast.max()>0 else int(ix[r+6])
        w=delta**(1+r%3)
        w=w/(1e-10+w.mean())+.01
        if r>=3:w[:45]=.01
        code=[w.tolist(),i,j]
        z=vector(x,code)
        pred=y[nearest(z,z,True)]
        choices.append(dict(code=code,loss=score(y,pred)/len(y),pred=pred.astype(int).tolist()))
    return choices

def train(x,y,parent,hist):
    options=propose(x,y,parent)
    now=np.array([r['loss']for r in options])
    picked=int(np.argmin(now+.5*hist))
    cut=int(now.argmin())
    return dict(options=options,history=hist.tolist(),picked=picked,cut=cut),.5*(hist+now)
