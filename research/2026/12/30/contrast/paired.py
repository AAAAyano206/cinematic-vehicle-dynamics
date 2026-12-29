from report import *
r=read(ROOTDIR/'results/second.json')
assert r['lock']==sha(ROOTDIR/'results/refit.json')
print('本表 raw 为已冻结的响应差臂，delta 为方向重拟合臂。\n')
summarize(r['rows']);pulse(r['pulse'])
print('\n## 主线和同亲代切断逐包差异\n')
for j in (12,21):
    row=r['rows'][j]
    for g in (1,2,3):
        a,b=[row['models'][row['arms']['delta'+k+str(g)]] for k in ('learn','cut')]
        d=np.array(a['errors'])-b['errors']
        print('-',j,'第',g,'代，轨迹相同',a['hash']==b['hash'],'，纯获益',int(sum((d<=0).all(1)&(d<0).any(1))),'，受损',int(sum((d>0).any(1))))
