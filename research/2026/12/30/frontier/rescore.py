import assessor
import route
import inspect
from closed import *
if __name__=='__main__':
    lock=read(RESULT/'route.json')
    assert lock['parent']==sha(RESULT/'lock.json')
    prev=read(RESULT/'lock.json')
    for tag,r in lock['rules'].items():
        assert all(e['src']!=tag for e in r['examples'])
        assert r==route.fit_rule(prev['rows'],tag)
    for rows in lock['rows'].values():
        r=rows[key]
        for g in range(3):
            a,b,c,d,h,i,j,s=r['runs'][8*g:8*g+8]
            assert a['parent']==s['parent']==j['parent']==b['parent']
            assert a['trials'][0]['h']==s['trials'][0]['h']
            assert not s['parent_center']
    assessor.ARMS=route.ARMS2
    body=inspect.getsource(assessor.report)
    target="('cut','reset','local')"
    assert body.count(target)==1
    exec(body.replace(target,"('cut','reset','local','static')"),vars(assessor))
    assessor.execute('route','replay',False)
