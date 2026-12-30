"""Run an explicitly reviewed physical module in a disposable fixed-input snapshot."""
import ast,hashlib,json,os,sys,tempfile,shutil,subprocess
from pathlib import Path

D=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def trial(name,approved):
    if not name.isidentifier() or not name.isascii():raise ValueError(name)
    path=D/(name+'.py')
    if path.is_symlink() or sha(path)!=approved:raise ValueError('unreviewed method version')
    files=[path]+[D/(k+'.py')for k in ['grow','solvercheck','regression']]
    for source in files:
        for node in ast.walk(ast.parse(source.read_text())):
            modules=([node.module] if isinstance(node,ast.ImportFrom) else
                     [m.name for m in node.names] if isinstance(node,ast.Import) else [])
            for module in modules:
                dep=D/(str(module)+'.py')
                if dep.is_file() and dep not in files:
                    if dep.is_symlink():raise ValueError('symbolic dependency')
                    files.append(dep)
    manifest={f.name:sha(f) for f in files}
    target=D/'results'
    names=[name+s for s in ('.json','-fixed.json','-lock.json')]
    if any((target/n).exists() for n in names):raise FileExistsError(name)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',OMP_NUM_THREADS='1')
    with tempfile.TemporaryDirectory() as tmp:
        research=Path(tmp)/'research'
        wd=research/'snapshot'
        (wd/'results').mkdir(parents=True)
        for folder in D.parent.glob('2026-12-30-*'):
            if folder!=D:(research/folder.name).symlink_to(folder,target_is_directory=True)
        for f in files:shutil.copyfile(f,wd/f.name)
        def ensure():
            if sha(path)!=approved or any(sha(wd/f)!=h or sha(D/f)!=h for f,h in manifest.items()):
                raise RuntimeError('source drift, refuse to publish')
        ensure()
        for script,arg in [('grow',name),('solvercheck','results/'+names[0])]:
            subprocess.run([sys.executable,'-B',script+'.py',arg],cwd=wd,check=True,timeout=240,env=env)
            ensure()
        data=wd/'results'
        lock=dict(method=approved,sources=manifest,outputs={n:sha(data/n) for n in names[:2]})
        (data/names[2]).write_text(json.dumps(lock,indent=2)+'\n')
        for n in names:
            with (target/n).open('xb') as f:f.write((data/n).read_bytes())
if __name__=='__main__':trial(*sys.argv[1:])
