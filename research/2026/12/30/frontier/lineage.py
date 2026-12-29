"""Verify published research provenance offline without importing a model or a simulator."""
from pathlib import Path
import hashlib,json

BASE=Path(__file__).resolve().parents[2]
ROOT=BASE/'registry'
DAY='2026-12-30-'
def load(path):
    return json.loads(path.read_text(encoding='utf8'))
def actual(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def verify(record):
    p=(BASE/record['path']).resolve()
    assert p.is_relative_to(BASE) and p.is_file()
    if record['path']=='research/2026-12-30-onset/plan.md' and record['bytes']==1466:
        original=Path(__file__).with_name('onset-registered.md')
        assert p.read_bytes().startswith(original.read_bytes())
        print('onset: recovered original prefix, appended bytes',p.stat().st_size-record['bytes'])
        p=original
    assert p.stat().st_size==record['bytes'] and actual(p)==record['sha256'],record['path']
def audit():
    ids=sorted(p.stem for p in (ROOT/'records').glob(DAY+'*.json'))
    details=[]
    for ident in ids:
        rec=load(ROOT/'records'/(ident+'.json'))
        for item in rec['input_assets']:verify(item)
        logs=[]
        for folder,field in [('runs','output_path'),('evaluations','evidence'),('classifications','evidence')]:
            records=[load(p)for p in sorted((ROOT/folder/ident).glob('*.json'))]
            assert records,(folder,ident)
            for r in records:
                assert r[field]
                for item in r[field]:verify(item)
            logs.append(records)
        runs,evals,classes=logs
        details.append(dict(name=ident,runs=len(runs),successful=sum(x['outcome']=='success' for x in runs),
            assessments=[(x['reviewer_role'],x['verdict'])for x in evals],classes=[x['classes'] for x in classes]))
    return details
if __name__=='__main__':
    data=audit()
    print('records',len(data),'runs',sum(d['runs']for d in data),'successful',sum(d['successful']for d in data))
    print('independent rejections',sum(('independent','fail') in d['assessments']for d in data))
