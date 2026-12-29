"""Audit archived dependencies, paired thresholds, and matched deployment receipts."""
from freeze import *
def verify():
    prior=(HERE/'plan.md').read_bytes()
    original=prior.rsplit(b'\n\n',1)[0]+b'\n'
    assert len(original)==1466
    assert hashlib.sha256(original).hexdigest()=='37d8f914ee71f7b1eae69e66a095be7270927d277fdb500da29ea4b5b21bab8f'
    for folder,content in [(HERE,original),(EXP_DIR,(EXP_DIR/'plan.md').read_bytes())]:
        rec=read(folder.parents[1]/'registry/records'/f'{folder.name}.json')['input_assets'][0]
        assert rec['sha256']==hashlib.sha256(content).hexdigest()
    freeze=read(EXP_DIR/'results/frozen.json')
    assert freeze['code']==sha(EXP_DIR/'policy.py')
    test=read(EXP_DIR/'results/test.json')
    assert test['lock']==sha(EXP_DIR/'results/frozen.json')
    active=read(EXP_DIR/'results/active.json')
    assert active['lock']==sha(EXP_DIR/'results/test.json')
    for source in freeze['sources'].values():
        for log in source['logs'].values():
            assert len(log['trials'])==6 and all(t['thresholds']==64 for t in log['trials'])
    assert len(test['rows'])==24
    for j,r in enumerate(test['rows']):
        for k,n in [('grid',300),('query',128)]:
            v=r[k]
            assert len(v['deltas'])==n and v['clips']==0
            if j not in (12,21):assert len(v['records'])==1
    for z in active['rows']:
        for n in (4,8,12):
            arms=[r for r in z['rows'] if r['n']==n]
            assert len(arms)==4
            left=set(arms[0]['seen']);right=set(arms[1]['seen'])
            assert len(left)==len(right)==n
            for r in arms:
                assert set(r['excluded'])==left|right
                assert not set(r['accepted']).intersection(left|right)
    print('verified')
if __name__=='__main__':verify()
