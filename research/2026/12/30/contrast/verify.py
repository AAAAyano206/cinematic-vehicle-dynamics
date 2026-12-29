"""Verify selectors and links without rerunning the simulations."""
from contrast import *
def verify():
    tags=[('lock','eval','contrast'),('refit','second','reweight')]
    for name,score,code in tags:
        path=ROOTDIR/f'results/{name}.json'
        fr=read(path);ev=read(ROOTDIR/f'results/{score}.json')
        assert fr['code']==sha(ROOTDIR/f'{code}.py')
        assert fr['source']==sha((F if name=='lock'else ROOTDIR)/'results/lock.json')
        assert ev['lock']==sha(path)
        assert len(ev['rows'])==24
        for j,row in enumerate(ev['rows']):
            origin=row['models'][row['arms']['start']]
            for a in row['models'].values():
                assert a['v1']==origin['v1'] and len(a['errors'])==128
                assert a['bad']==a['gridbad']==0
            if j not in (12,21):
                assert len(row['arms'])==1
                continue
            r=fr['rows'][str(j)]
            for key,v in r['programs'].items():assert digest(unpack(v))==key
            assert all(row['arms'][k]==v for k,v in r['deployed'].items())
            for arm,logs in r['runs'].items():
                for g,l in enumerate(logs,1):
                    assert l['main']['parent']==l['cut']['parent']
                    assert l['reset']['parent']==r['base']
                    for label in ('main','cut','reset'):
                        rec=l[label]
                        assert len(rec['trials'])==6
                        eligible=[t for t in rec['trials']if not t['clips']and t['loss']<rec['prior']]
                        winner=min(eligible,key=lambda x:x['loss'])['hash'] if eligible else rec['parent']
                        assert winner==rec['winner']
                        if label!='reset':assert winner==r['deployed'][arm+('learn'if label=='main'else 'cut')+str(g)]
            for sample in ev['pulse'][str(j)]['records']:
                assert sample['n']==min(sample['lengths'].values())<=97
    print('verified')
if __name__=='__main__':verify()
