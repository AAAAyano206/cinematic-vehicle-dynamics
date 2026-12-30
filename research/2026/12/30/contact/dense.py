"""Reject isolated floaters in both the physics hull and the scan before motion."""
from pathlib import Path
import sys
s=Path(sys.argv[1]).read_text()
s=s.replace('    weights[patch]=', '''    from scipy.spatial import cKDTree
    cabin_points=np.stack((f,l,h),axis=1)
    near=cKDTree(cabin_points[patch]).query_ball_point(cabin_points[patch],.07,return_length=True)
    isolated=patch.copy()
    isolated[patch]=(near<6)
    patch&=~isolated
    print('removed',isolated.sum(),'retained',patch.sum())
    weights[patch]=''').replace('topmask=t.as_tensor((cabin>.88)&(h>1.19),device=D)','topmask=t.as_tensor(patch,device=D)').replace("    opacity=s['a'].sigmoid()","    opacity=s['a'].sigmoid();opacity[t.as_tensor(isolated,device=D)]=0.").replace('contact30/hull.json','contact30/dense.json')
s=s.replace('v[ConvexHull(v).vertices].tolist()', 'v[ConvexHull(v).vertices].tolist() if len(v)>3 else v.tolist()')
Path(sys.argv[2]).write_text(s)
