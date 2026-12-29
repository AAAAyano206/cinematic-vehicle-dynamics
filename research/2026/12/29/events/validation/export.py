"""Recover diagnostics when the original worker de-duplicates identical programs.
Use the sealed parent process and all equality checks. Force worker re-execution
instead of cache reads. Only the optional per-name trajectory files can differ.
"""
import sys,subprocess,tempfile
from pathlib import Path
src=Path(__file__).resolve().parents[1]/'code'
sys.path.insert(0,str(src))
import trial
original=subprocess.run
with tempfile.TemporaryDirectory()as folder:
    worker=Path(folder)/'worker.py'
    text=(src/'worker.py').read_text()
    assert text.count('if key in computed:')==1
    worker.write_text('import sys;sys.path.insert(0,'+repr(str(src))+')\n'+
                      text.replace('if key in computed:', 'if False:'))
    def uncached(args,*a,**kw):
        if args[2]==str(src/'worker.py'):args[2]=str(worker)
        return original(args,*a,**kw)
    subprocess.run=uncached
    trial.main('reveal')
