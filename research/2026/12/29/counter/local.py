"""Reproduce search with one change to the scope of the generated edit."""
from archive import *
import search

def scoped(child,stage,term,factor,val):
    a,_,_=rollout(child,val)
    v=a['v'][:,:-1]
    eligible=(a['q'][:,:-1]<=0)&((v<0)==(stage==2))
    bound=float(np.max(abs(v[eligible]),initial=0.)*.11)
    block=child[stage]
    gate=(8,(2,2,0,0.),0,bound)
    block['terms'].append((1,block['terms'][term],gate,0.))
    block['weights'].append([(factor-1)*block['weights'][term][0],0.])
    return bound

if __name__=='__main__':
    execute(lambda:search.main(scoped),'local')
