from common import *
import common
def build(path):
    subprocess.run(['c++','-std=c++17','-ffp-contract=off','-O3','-fPIC','-shared',
                    str(Path(__file__).with_name('runner.cpp')),'-o',str(path)],check=True)
def load(path):
    global lib
    lib=ct.CDLL(str(path))
    common.lib=lib
    lib.integrate.argtypes=[ct.c_int]+[ct.c_void_p]*7
    lib.integrate.restype=ct.c_int

def pack(program):
    table=np.zeros((4,500,6))
    sizes=np.zeros(4,dtype=np.int32)
    for i,model in enumerate(program):
        table[i,499,3]=model.get('reaction',0.)
        for j,(feature,rate,gate,weights) in enumerate(model.get('memory',[])):
            ensure(j<3 and 0<=feature<9+j and 0<rate<=1 and 0<=gate<=3,'causal register')
            table[i,496+j,3:]=weights
            table[i,496+j,:3]=feature,rate,gate
        memo={}
        def compile(t):
            if type(t)==int:
                ensure(0<=t<13,'variable')
                return t
            if t in memo:return memo[t]
            op,a,b,k=t
            l=compile(a);r=compile(b)
            ensure(0<=op<=9 and sizes[i]<496,'invalid syntax')
            table[i,sizes[i],:4]=[op,l,r,k]
            memo[t]=int(sizes[i])+13
            sizes[i]+=1
            return memo[t]
        for term,coef in zip(model['terms'],model['weights']):
            slot=compile((0,term,0,0.))
            table[i,slot-13,4:]+=coef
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
