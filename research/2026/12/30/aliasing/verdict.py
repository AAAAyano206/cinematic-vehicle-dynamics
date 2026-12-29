from selectors0 import *
def judge0():
    spec=importlib.util.spec_from_file_location('fixed_gate',B.parent/'decision.py')
    decision=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(decision)
    decision.B=DEST
    write(DEST/'decision.json',decision.evaluate_file('eval.json'))
if __name__=='__main__':judge0()
