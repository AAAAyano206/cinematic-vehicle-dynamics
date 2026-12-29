"""GPU z-buffer coverage diagnostic for raw measured parts before trim and glass thickening."""
import torch as t,sys,json,numpy as np
from pathlib import Path
from palette import classify
import math,time
root=Path(__file__).resolve().parents[1];start=time.time()
t.set_num_threads(2);t.set_grad_enabled(False)
with np.load(root/'car/shell.npz') as npz:x,f=npz['x'],npz['f']
parts=json.loads((root/'car/stats.json').read_text())['areas']
g=t.device('cuda')
keys=['seat','steering','dashboard','tire','glass','windshield']
group=[];opaque=[]
for p in parts:
 k=classify(p['id'],p['name'])
 if k=='ignore':continue
 a=f[p['start']:p['start']+p['faces']]
 if k not in ('glass','windshield'):opaque.append(a)
for k in keys:
 fs=[f[p['start']:p['start']+p['faces']] for p in parts if classify(p['id'],p['name'])==k]
 group.append(np.unique(np.concatenate(fs)))
x[:,0]+=2.40354
groups=[np.unique(np.concatenate(opaque))]+group
v=t.as_tensor(x[np.concatenate(groups)],dtype=t.float32,device=g)
size=[len(s) for s in groups]
result={}
for i in range(int(sys.argv[1]),480,int(sys.argv[2])):
 a=math.radians(28+126*i/479);c,s=math.cos(a),math.sin(a);h=1.32+.49*math.sin(a+.4)
 b=math.atan2(h-.735,8.9);u,w=math.cos(b),math.sin(b)
 rot=t.tensor([[-s,c,0],[c*w,s*w,-u],[-c*u,-s*u,-w]],device=g)
 p=(v-t.tensor([8.9*c,8.9*s,h],device=g))@rot.T
 uv=(p[:,:2]*(1280*52/36)/p[:,2:]+t.tensor([640.,360.],device=g)).round().long()
 pix=(uv[:,0]+1280*uv[:,1]).split(size);d=p[:,2].split(size)
 z=t.full((1280*720,),float('inf'),device=g)
 z.scatter_reduce_(0,pix[0],d[0],'amin')
 z=-t.nn.functional.max_pool2d(-z.view(1,1,720,1280),5,1,2).flatten()
 result[i]=[int((dd<=z[px]+.012).sum()) for px,dd in zip(pix[1:],d[1:])]
print(json.dumps(dict(device=t.cuda.get_device_name(),seconds=time.time()-start,keys=keys,counts=size[1:],trace=result)),flush=True)
