from learn import *
rows=read(HERE/'results'/('adaptive.json' if '--adaptive' in sys.argv else 'onset.json'))['rows']
assert len(rows)==24
print('# 固定开发回归\n\n父代指前一代实际部署。逐题退步按位置、速度、末速符号错误、比动能依次列出。清空每次从起点重试，报告截至该代最好部署。\n')
print('|臂|相对|新提案数|限幅|增长比超8|最坏增长|轨迹变化包数|严格胜格|逐题退步|\n|---|---|---:|---:|---:|---:|---:|---:|---|')
def info(r,k):
    return r['assessed'][r['models'][k]]
def data(r,k):
    if k=='start':return r['logs']['learn1']['before']
    if k.startswith('reset'):return min(r['logs']['clean'+str(t)]['after']for t in range(1,int(k[-1])+1))
    return r['logs'][k]['after']
def line(a,b):
    vals=np.array([data(r,a)for r in rows])
    losses=np.zeros(4,int)
    wins=changed=trials=0
    for r in rows:
        l,h=info(r,a),info(r,b)
        wins+=int(improves(l['table'],h['table'])[1].sum())
        losses+=(np.array(l['errors'])>np.array(h['errors'])).sum(0)[[0,1,3,4]]
        changed+=l['hash']!=h['hash']
        trials+=len(r['logs'].get(a.replace('reset','clean'),{}).get('trials',[]))
    print(f"|{a}|{b}|{trials}|{int(vals[:,0].sum())}|{int(vals[:,1].sum())}|{vals[:,2].max():.5f}|{changed}|{wins}/96|{' / '.join(map(str,losses))}|")
line('start','start')
for g in (1,2,3):
    a='learn'+str(g);parent='start'if g==1 else 'learn'+str(g-1)
    line(a,parent)
    for k in (['reset'] if g==1 else ['cut','reset']):
        b=k+str(g);line(b,parent);line(a,b)
line('learn3','start')
print('\n同臂重复列用于不同配对，不重复计费。全部候选均经过支持检验及全探测重放。')
