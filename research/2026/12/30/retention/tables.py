from pathlib import Path
import runpy,contextlib
env=runpy.run_path(str(Path(__file__).with_name('grade.py')))
for result,table in [('eval','table'),('replay','replay')]:
    rows=env['read'](env['OUT']/(result+'.json'))['rows']
    with (env['HERE0']/'review'/(table+'.md')).open('w')as f,contextlib.redirect_stdout(f):
        env['summarize'](rows)
