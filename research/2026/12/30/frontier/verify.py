from closed import *
def audit(src,tag):
    l=read(RESULT/(src+'.json'))
    e=read(RESULT/(tag+'.json'))
    gates=read(RESULT/(tag+'-gate.json'))
    assert e['lock']==sha(RESULT/(src+'.json')) and gates['sha']==sha(RESULT/(tag+'.json'))
    for k,rows in l['rows'].items():
        r=rows[key]
        assert all(digest(m)==h for h,m in r['programs'].items())
        for g in range(3):
            group=r['runs'][g*8:g*8+8]
            a,b,c,d,h,i,j,s=group
            assert a['parent']==b['parent']==c['parent']==j['parent'] and d['parent']==root
            for entry in group:
                assert len(entry['trials'])==6
                inc=entry['incumbent']
                allowed=[inc]
                for t in entry['trials']:
                    err=np.array(r['errors'][t['h']])-r['errors'][inc]
                    assert np.flatnonzero((err>0).any(1)).tolist()==t['rows']
                    if not t['over'] and not t['rows']:allowed.append(t['h'])
                assert min(allowed,key=r['cost'].get)==entry['winner']
        print(k,'wins',[a['passed']for a in gates['decisions'][k]],'replaced',
              [a['winner']!=a['incumbent']for a in r['runs']if a['arm']=='learn'])
        for hz,test in (e.get('extra') or {}).get('tests',{}).items():
            y=test[k]
            print(hz,[round(float(np.mean(np.array(y[t]['errors'])[:,2])),6)for t in ('learn','cut','blind','forget','instant')],y['learn']['miss'])
if __name__=='__main__':audit('route','replay')
