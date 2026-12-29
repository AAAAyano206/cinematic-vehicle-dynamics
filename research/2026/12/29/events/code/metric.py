"""Separate causal events and end-of-window censoring."""
from common import np
from event import observe

def readout(states,hz):
    a=observe(states,hz)
    # Right-censor an unfinished second compression even when partial impulse exists.
    censored=np.isfinite(a[:,4])&(states['q'][:,-1]>0)
    for i in np.flatnonzero(censored):
        start=round(a[i,4]*hz/1000)
        censored[i]=bool((states['q'][i,start:]>0).all())
    return np.column_stack([a,censored.astype(float)])

def loss(p,y):
    """Five equal event channels. Missing-vs-present costs one full scale."""
    scales=np.array([1.,320.,320.,10.,320.,100.])
    a=p[...,:6];b=y[...,:6]
    delta=abs(a-b)/scales
    z=np.where(np.isfinite(delta),delta,np.isfinite(a)!=np.isfinite(b)).astype(float)
    z[...,5]+=abs(p[...,6]-y[...,6])
    return z

def encode(x):
    return np.where(np.isfinite(x),x,-1.).tolist()

def decode(x):
    a=np.asarray(x,dtype=float)
    return np.where(a==-1.,np.nan,a)

def signature(pred,y):
    z=loss(pred,y)
    peak=z[:,0]/100
    event=z[:,1:].mean(1)
    cost=peak+event
    columns=z.mean(0)
    return dict(loss=float(cost.mean()+.2*cost.max()),tail=float(cost.max()),
        mean=columns.tolist(),miss=np.r_[((~np.isfinite(pred[:,:6]))&np.isfinite(y[:,:6])).sum(0),
                      (np.isfinite(pred[:,:6])&(~np.isfinite(y[:,:6]))).sum(0),
                      (pred[:,6]!=y[:,6]).sum()].tolist())
