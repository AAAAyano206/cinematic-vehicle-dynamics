from causal import *
if __name__=='__main__':
    assert not (RESULT/'causaltest.json').exists()
    st=time.monotonic()
    parent=read(RESULT/'causal.json')
    assert parent['code']==sha(HERE/'causal.py')
    assert fit_policy(parent['rows'])==parent['fitted']
    rule=parent['fitted']['best']['rule']
    test=evaluate(True,parent)
    results=summarize0(test['rows'],rule)
    new=results['new']
    passed=all(new['mean']<r['mean'] and new['worst']<=r['worst'] and new['mistakes']<r['mistakes']
               for k,r in results.items()if k!='new')
    for h in parent['cache']:
        assert test['cache'][h]==parent['cache'][h]
        del test['cache'][h]
    test.update(seconds=time.monotonic()-st,comparison=results,passed=passed,parent=sha(RESULT/'causal.json'))
    write(RESULT/'causaltest.json',test)
    print(test['seconds'],test['new_calls'],passed)
    for k,r in results.items():print(k,r['mean'],r['worst'],r['mistakes'])
