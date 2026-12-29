from selectors0 import *
code=(B.parent/'decision.py').read_text().split("if __name__")[0]
assert code.count('repeat.json')==1
ns={}
exec(code.replace('repeat.json','protect.json'),ns)
ns['B']=DEST
result=ns['evaluate_file']('recheck.json')
write(DEST/'gate.json',result)
for k,v in result['conditions'].items():
    print(k,v['passed'],v['groups'][2]['cut3'])
