"""Learn whether counterfactual disagreements predict out-of-trajectory gains."""
import numpy as np

def features(q,v,peak,x):
    return np.stack([q,q*x[:,0,None],v/100,v*x[:,1,None]/100,q*q,q*v,
                     peak,peak-q,peak*q,peak*v],-1)*(q>0)[...,None]

def block(P,F):
    P=P.reshape(-1,P.shape[-1]);F=F.ravel()
    return P.T@P,P.T@F

def weights(G,b):
    return [np.linalg.solve(G[:d,:d]+np.eye(d)*1.e-5,b[:d])for d in (6,10)]

class Rival:
    def __init__(self,x,q,v,f,pilot):
        self.x=x
        self.test=np.setdiff1d(np.arange(len(x)),pilot)[-8:]
        base=np.setdiff1d(np.arange(len(x)),self.test)
        peak=np.maximum.accumulate(q,1)
        P=features(q,v,peak,x)
        self.G,self.b=block(P[base],f[base])
        self.testP=P[self.test];self.testY=f[self.test]
        self.peak=peak
        # Identical pre-step state and reference next step, two possible interventions.
        dv=np.where(v[:,:900]>0,-1.,1.)
        def phi(delta):
            z=q[:,1:901]+delta/4800
            return features(z,v[:,1:901]+delta,np.maximum(peak[:,:900],z),x)
        self.diff=phi(dv)-phi(0)
        self.rewards=[]
    def uncertainty(self):
        a,b=weights(self.G,self.b)
        u=abs(self.diff[:,:,:6]@a-self.diff@b)
        return np.log1p(u)
    def add(self,i,k,B,sign,q,v,f):
        h=slice(k+1,k+385)
        z=q[i,h]+B[:,0]*sign/10
        speed=v[i,h]+B[:,1]*sign*10
        force=f[i,h]+B[:,2]*sign*10000
        peak=np.maximum.accumulate(np.maximum(self.peak[i,k],z))
        P=features(z[None],speed[None],peak[None],self.x[i:i+1])
        def loss():
            return np.mean([np.mean(abs(np.maximum(0,self.testP[:,:,:len(w)]@w)-self.testY))
                           for w in weights(self.G,self.b)])
        before=loss()
        G,b=block(P,force)
        self.G+=G;self.b+=b
        self.rewards.append(float(before-loss()))

def correct(U,X,Y,fit):
    code=fit(X,Y)
    if not code:return U,[],False
    def calc(A):return sum(w*np.prod(A[...,term],axis=-1)for term,w in code)
    # Score leave-one-intervention-out predictions against the same folds' means.
    errors=[];baseline=[]
    for j in range(len(X)):
        keep=np.arange(len(X))!=j
        c=fit(X[keep],Y[keep])
        s=sum((w*np.prod(X[:,t],axis=1)for t,w in c),start=np.zeros(len(X)))
        ref=Y[keep].mean()-Y[j]
        errors.append(abs(ref+s[j]-s[keep].mean()));baseline.append(abs(ref))
    if np.mean(errors)>=np.mean(baseline):return U,code,False
    p=calc(X)
    return (p.mean(),p.std()),code,True
