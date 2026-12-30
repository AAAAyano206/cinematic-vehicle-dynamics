"""Check timing anchors and all media links against the committed tree."""
import numpy as np, pathlib, json, re, subprocess
d=pathlib.Path(__file__).resolve().parent
a=np.load(d.parent/'2026-12-29-coupled/cushion/motion.npz')
assert np.flatnonzero(a['loads'][:,1]>0)[0]==np.flatnonzero(a['roof'][:,0,:,1].sum(1)>0)[0]==339
for name,delay in [('onset',0),('late',1)]:
 cfg=json.loads((d/(name+'.json')).read_text())
 assert len(cfg['events'])==83 and min(e['frame'] for e in cfg['events'])==345
 assert cfg['delay']==delay and max(e['token'] for e in cfg['events'])+delay<28
for p in d.glob('*.md'):
 for link in re.findall(r'\]\(([^)#]+)',p.read_text()):
  if not link.startswith('http'):assert (d/link).exists(),(p,link)
pairs=json.loads((d/'pairs.json').read_text())
assert len(pairs)==26
for name in pairs:
 for speed in ['normal','slow']:
  path=d/name/(speed+'.mp4')
  subprocess.run(['git','ls-files','--error-unmatch',str(path)],check=True,stdout=subprocess.DEVNULL,cwd=d)
print('26 pairs, links, roof clocks OK')
