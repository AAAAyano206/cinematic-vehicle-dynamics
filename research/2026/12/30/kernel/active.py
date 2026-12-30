"""Strict active-prefix replay. Never import the random arm or feed a future label to fit."""
from pathlib import Path
from loop import arrays,actions,stats,F,D,out,sha
import numpy as np
import sys,json,importlib,time
def run(name):
    start=time.monotonic()
    target=out/(name+'-prefix.json')
    assert not target.exists()
    model=importlib.import_module(name)
    source=F/'grammar.json'
    records=json.loads(source.read_text())['active']
    previous=None
    logs=[]
    for g in (1,2,3):
        x,y=arrays(records[:8*g])
        newx,newy=arrays(records[8*g-8:8*g])
        full=model.fit(x.copy(),y.copy(),previous)
        cut=model.fit(x.copy(),y.copy(),None)
        reset=model.fit(newx.copy(),newy.copy(),None)
        previous=json.loads(json.dumps(full,allow_nan=False))
        row={}
        for arm,m in [('full',full),('cut',cut),('reset',reset)]:
            row[arm]=dict(model=m,fit=stats(actions(model,m,x),y))
            if g<3:
                u,r=arrays(records[8*g:8*g+8])
                row[arm]['next']=stats(actions(model,m,u),r)
        logs.append(row)
        print(name,g,[(k,v.get('next',{}).get('mean'))for k,v in row.items()])
    target.write_text(json.dumps(dict(seconds=time.monotonic()-start,logs=logs,code=sha(D/(name+'.py')),
        source=sha(source),runner=sha(Path(__file__))),allow_nan=False,indent=1)+'\n')
if __name__=='__main__':run(sys.argv[1])
