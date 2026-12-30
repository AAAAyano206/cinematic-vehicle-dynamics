"""Verify repository artifacts without solving or reading a hidden problem."""
from pathlib import Path
import json,hashlib
d=Path(__file__).parent
p=d/'results'
def read(f):return json.loads(f.read_text())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def verify():
    assert __debug__
    names=set()
    for f in p.glob('*-lock.json'):
        m=read(f)
        assert all(sha(d/k)==v for k,v in m['sources'].items()),f
        assert all(sha(p/k)==v for k,v in m['outputs'].items()),f
    for f in p.glob('*.json'):
        rec=read(f)
        if not isinstance(rec,dict):continue
        if 'deployed' in rec:
            assert rec['code']==sha(d/(f.stem+'.py')) and rec['runner']==sha(d/'grow.py')
            fixed=read(p/(f.stem+'-fixed.json'))
            assert fixed['clock']==sha(d/'solvercheck.py') and fixed['parent']==sha(f)
            assert len(rec['log'])==15 and len(rec['deployed'])==16
            for row in rec['log']:
                a=row['attempt']
                h=hashlib.sha256(json.dumps(a['winner'],sort_keys=True,allow_nan=False).encode()).hexdigest()
                assert h==rec['deployed'][row['key']]
                assert 1<=a['rollouts']<=6
            names.add(f.stem)
        if f.name.endswith('-test.json'):
            assert rec['runner']==sha(d/'intervene.py') and rec['code']==sha(d/(f.name[:-10]+'.py'))
            assert len(rec['records'])==7 and all(len(v)==3 for v in rec['records'].values())
    print('physical chains',sorted(names))
    assert len(names)>=5
    for k in ['particles','gpu']:
        rows=read(p/(k+'.json'))
        assert len(rows)==12 and len({r['seed']for r in rows})==12
        assert all(r['code']==sha(d/('search.py'if k=='particles'else 'neural.py'))for r in rows)
    assert read(p/'dispatch.json')['e']['source']==sha(p/'particles.json')
    assert read(p/'rates.json')['source']==sha(p/'splitfit.json')
    assert all(sha(d/k)==v for k,v in read(p/'transfer.json')['code'].items())
    root=d.resolve().parents[1]
    folder=root/'registry/runs/2026-12-30-kernel'
    runs=list(folder.glob('*.json'))
    if runs:
        for rec in runs:
            for item in read(rec)['output_path']:
                assert sha(root/item['path'])==item['sha256'],rec
        print('verified run receipts',len(runs))
if __name__=='__main__':verify()
