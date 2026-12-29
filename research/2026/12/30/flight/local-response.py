"""First post-impulse response, not a fixed-position partial derivative."""
from replay import *

def audit():
    print('# 首个脉冲后步的局部响应\n')
    print('仅比较正负两支的参考和三种末代、基线均离面的配对。表内为两支加速度之差除以速度之差，每秒。正负两支位置同时改变，不能按速度偏导解释。\n')
    print('|包|方程|有效|中位数|与参考异号|绝对差中位数|\n|---|---|---:|---:|---:|---:|')
    data=read(F/'results/lock.json')['rows']
    for j,(row,train,q,trace,y)in enumerate(cases()):
        if str(j)not in data:continue
        r=data[str(j)];base=models(j,row,train)[1][0]
        idx=r['intervention']['idx'];steps=np.array(r['intervention']['steps'])
        x=np.array(r['x'])[idx];first=rollout(base,x)[0]['v'][:,1]
        kicks=[np.column_stack((steps,np.full(len(x),a)))for a in (-.5,.5)]
        pairs={'reference':[trace(row['task'],x,HZ,k)for k in kicks]}
        for name in ('start','full','plain','static'):
            p=base if name=='start' else unpack(r['programs'][r['deployed'][name+'learn3']])
            pairs[name]=[replay(p,x,first,k)[0]for k in kicks]
        h=np.arange(len(x));k=steps+1
        valid=np.logical_and.reduce([a['q'][h,k]<=0 for pair in pairs.values()for a in pair])
        for name,(a,b)in pairs.items():
            dv=(b['v']-a['v'])[h,k]
            assert np.allclose(dv,1)and np.allclose((b['q']-a['q'])[h,k],dv/HZ)
            response=(((b['v']-a['v'])[h,k+1]-dv)*HZ/dv)[valid]
            if name=='reference':ref=response
            print(f'|{j}|{name}|{len(response)}|{np.median(response):.5f}|{sum(np.sign(ref)!=np.sign(response))}|{np.median(abs(response-ref)):.5f}|')
if __name__=='__main__':
    with tempfile.TemporaryDirectory()as tmp:
        setup(Path(tmp));compile_replay(Path(tmp));audit()
