"""Post hoc identifiability audit, cached acceleration labels only."""
from observe import *
d=read(B/'lock.json')['data']
plans=np.array(d['plans'])
idx=np.flatnonzero(plans[::2,1]==plans[1::2,1])
grid=np.linspace(.25,15,2951)
def inspect_curve(ids):
    p=np.array(d['p'])[ids].ravel()
    y=(np.array(d['acc'])+np.array(d['noise']))[ids].ravel()
    z=np.sin(grid[:,None]*p)
    b=(z@y)/(z*z).sum(1)
    cost=np.linalg.norm(y-z*b[:,None],axis=1)
    best=int(cost.argmin())
    near=grid[cost**2<=cost.min()**2+.4**2]
    return dict(points=len(p),best=float(grid[best]),width=float(np.ptp(near)),
                cost=float(cost[best]),median_det=float(np.median(plans[ids,4])))
if __name__=='__main__':
    r={label:[inspect_curve(rows*2+j)for j in (0,1)]for label,rows in [('all',np.arange(24)),('same',idx)]}
    write(B/'pairs.json',dict(rows=r,matched=idx.tolist(),parent=sha(B/'lock.json')))
    print(r)
