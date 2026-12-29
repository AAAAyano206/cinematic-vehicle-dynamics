"""Choose interventions from training histories, induce a signed response coordinate."""
import numpy as np

def experiment(x,a,trace,t):
    ids=np.flatnonzero(np.arange(48)%4!=3)
    q,v,f=[a[k][ids,:-1] if k!='f' else a[k][ids] for k in ('q','v','f')]
    # Residual from a memoryless local force model identifies informative states.
    M=np.stack([q,v,q*x[ids,0,None],v*x[ids,1,None],np.maximum(q,0)**2],-1)
    use=q>0
    err=np.where(use,abs(f-M@np.linalg.lstsq(M[use],f[use],rcond=None)[0]),0.)
    rng=np.random.default_rng(8317)
    result={}
    for name in ['active','random']:
        tick=np.argmax(err[:,:900],1)
        rows=np.argsort(-err[np.arange(len(ids)),tick])[:12]
        if name=='random':
            rows=rng.choice(len(ids),12,replace=False)
            tick=rng.integers(1,900,len(ids))
        ix=ids[rows];k=tick[rows].clip(1,899)
        impulse=np.where(v[rows,k]>0,-1.,1.)
        b=trace(t,x[ix],4800,np.column_stack([k,impulse]))
        T=k[:,None]+1+np.arange(384)
        def delta(field):
            return (b[field][np.arange(12)[:,None],T]-a[field][ix[:,None],T])/impulse[:,None]
        for r,i in enumerate(ix):
            for key in a:assert np.array_equal(a[key][i,:k[r]+1],b[key][r,:k[r]+1])
        assert np.allclose(delta('v')[:,0],1.)
        # Learn a projection from differential trajectories, not an oracle state.
        blocks=np.stack([delta('q')*10,delta('v')*.1,delta('f')/10000],-1)
        basis=np.linalg.svd(blocks.reshape(-1,3),full_matrices=False)[2]
        modes=[]
        for coeff in basis:
            coeff=coeff*np.sign(coeff[np.argmax(abs(coeff))])
            z=blocks@coeff
            cov=np.mean(z[:,:-1]*z[:,1:])
            pole=float(np.clip(cov/(np.mean(z[:,:-1]**2)+1e-15),0,.999))
            modes.append(dict(coeff=coeff.tolist(),pole=pole,energy=float(np.mean(z*z))))
        result[name]=dict(ids=ix.tolist(),times=k.tolist(),impulse=impulse.tolist(),modes=modes,
           response=blocks[:,::12].tolist())
    return result
