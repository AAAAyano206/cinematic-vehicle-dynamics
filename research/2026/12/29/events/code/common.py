import ctypes as ct
import sys,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'
PREV=ROOT.parent/'2026-12-29-discovery/code'
sys.path.append(str(PREV))
from design import np,inputs,sha,digest,read,write,ensure

def build(path):
    subprocess.run(['c++','-std=c++17','-ffp-contract=off','-O3','-fPIC','-shared',
                    str(ROOT/'code/runner.cpp'),'-o',str(path)],check=True)
def load(path):
    global lib
    lib=ct.CDLL(str(path))
    lib.integrate.argtypes=[ct.c_int]+[ct.c_void_p]*7
    lib.integrate.restype=ct.c_int

def pack(program):
    table=np.zeros((4,500,6))
    sizes=np.zeros(4,dtype=np.int32)
    for i,model in enumerate(program):
        table[i,499,3]=model.get('reaction',0.)
        memo={}
        def compile(t):
            if type(t)==int:
                ensure(0<=t<10,'variable')
                return t
            if t in memo:return memo[t]
            op,a,b,k=t
            l=compile(a);r=compile(b)
            ensure(0<=op<=9 and sizes[i]<499,'invalid syntax')
            table[i,sizes[i],:4]=[op,l,r,k]
            memo[t]=int(sizes[i])+10
            sizes[i]+=1
            return memo[t]
        for term,coef in zip(model['terms'],model['weights']):
            slot=compile((0,term,0,0.))
            table[i,slot-10,4:]+=coef
    return table,sizes

def rollout(prog,x):
    X=np.ascontiguousarray(x,dtype=float)
    ensure(X.shape==(len(X),3) and len(prog)==4,'dimensions')
    table,sizes=pack(prog)
    q=np.empty((len(x),1537));v=np.empty_like(q);f=np.empty((len(x),1536))
    counts=np.zeros((len(x),4),dtype=np.int32)
    bad=lib.integrate(len(x),*[arr.ctypes.data for arr in (X,table,sizes,q,v,f,counts)])
    ensure(bad>=0,'invalid rollout')
    return dict(q=q,v=v,f=f),bad,counts.sum(0).tolist()
