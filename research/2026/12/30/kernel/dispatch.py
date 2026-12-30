"""Produce a scientific amendment request only from a development trace."""
import sys,json,hashlib
from pathlib import Path
d=Path(__file__).parent
def request(name):
    assert name.isidentifier()
    evidence=d/'results'/(name+'.json')
    raw=evidence.read_bytes()
    data=json.loads(raw)
    assert hashlib.sha256((d/(name+'.py')).read_bytes()).hexdigest()==data['code']
    failures=[]
    for run in data['log']:
        if not run['key'].startswith('full'):continue
        trials=run['attempt']['trials']
        if data['deployed'][run['key']]==data['deployed'][run['prior']]:
            failures.append(dict(generation=run['key'],trial_count=len(trials),
               harm=[len(t.get('harmed',[]))for t in trials],cost=[t.get('cost')for t in trials]))
    return dict(parent=name,sha256=hashlib.sha256(raw).hexdigest(),counterexamples=failures,
           route='replace_generator' if len(failures)>=2 else 'audit',
           request='请依据开发反例自行检索、构造假设、修改候选方法源码，保留冻结父版和拒绝理由。禁止读取固定回归结果、留出或盲题。')
if __name__=='__main__':print(json.dumps(request(sys.argv[1]),ensure_ascii=False))
