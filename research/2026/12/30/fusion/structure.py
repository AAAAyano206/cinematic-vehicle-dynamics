"""Actual frame-start damage and integrated work, no future sample in the displayed history."""
import json,cv2 as cv,numpy as np,subprocess
from pathlib import Path
d=Path(__file__).resolve().parent
def load(k):
    return np.load(d/'solver'/k/'motion.npz')
def links(m):
    work=np.cumsum(m['roof'][:,0,:,15],axis=0)
    u=np.clip((work-350)/150,0,1)
    coef=(1-.35*work/(work+600))*(1-u*u*(3-2*u))
    edges=[(i,k) for i in range(16) for k in (i+1,i+4) if k<16 and (k==i+4 or i//4==k//4)]
    return edges,np.minimum(*np.split(coef[:,np.array(edges).T],2,axis=1))[:,0]
def run():
    m=load('shear10001')
    ctrl=load('intact10001')
    edges,coef=links(m)
    x=m['teacher']
    b=m['cap'][:,0]*1000
    assert np.all(np.diff(coef,axis=0)<=1e-12)
    assert np.array_equal(ctrl['teacher'][:340],x[:340])
    results={}
    for scale in (1,2,4,8):
        n='shear1000'+str(scale)
        dep=load(n)
        t=json.loads((d/'solver'/n/'solve.json').read_text())
        _,c=links(dep)
        results[n]=dict(events=t['events'],slide_m=t['inverted_m'],start=t['metrics']['inverted_from'],
            gap_mm=t['metrics']['geometry']['roof']['min_mm'],final_door_mm=float(dep['teacher'][-1,20]*1000),
            peak_set_mm=float(dep['cap'][:,0].max()*1000),links_lost=int((c[-1]==0).sum()),
            broken=[dict(edge=edges[j],end_of_window=int(np.where(c[:,j]==0)[0][0])) for j in np.where(c[-1]==0)[0]])
    results['delta_vs_intact']=dict(peak_set_difference_mm=float(np.abs(b-ctrl['cap'][:,0]*1000).max()),max_xy_mm=float(np.linalg.norm(x[:,:2]-ctrl['teacher'][:,:2],axis=1).max()*1000))
    (d/'structure.json').write_text(json.dumps(results,indent=2)+'\n')
    out=d/'structure';out.mkdir(exist_ok=True)
    p=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1536x864','-r','120','-i','-','-c:v','libx264','-threads','3','-crf','15','-pix_fmt','yuv420p',str(out/'normal.mp4')],stdin=subprocess.PIPE)
    cv.setNumThreads(1)
    for f in range(480):
        im=np.full((864,1536,3),(30,23,19),np.uint8)
        def label(v,x,y,s=.85,color=(242,242,223)):
            cv.putText(im,str(v),(x,y),0,s,color,2,cv.LINE_AA)
        label('ROOF  /  MATERIAL HISTORY',60,75,1.3)
        label(f'P{f:03d}     {f/120:.3f} s',1120,74,1.1)
        label('FRONT   >',662,155)
        pos=[(130+190*(j//4),236+145*(j%4)) for j in range(16)]
        strength=coef[f-1] if f else np.ones(len(edges))
        for (i,j),a in zip(edges,strength):
            if a>0:cv.line(im,pos[i],pos[j],(172,175,50),max(2,round(a*16)),cv.LINE_AA)
            else:
                u,v=np.mean([pos[i],pos[j]],axis=0).astype(int)
                cv.drawMarker(im,(u,v),(63,90,255),cv.MARKER_TILTED_CROSS,32,5)
        for j,(u,v) in enumerate(pos):
            cv.circle(im,(u,v),48,(70,65,50+int(min(200,b[f,j]*2))),-1,cv.LINE_AA)
            label(f'{b[f,j]:.1f}',u-34,v+9,.82)
        label('Permanent crush (mm)',85,803)
        label('Broken links',900,222)
        label(f'{sum(strength==0):02d} / 24',900,295,1.7,(96,153,255))
        label('Left door set',900,407)
        label(f'{x[f,20]*1000:.2f} mm',900,479,1.7)
        label('Body roll',900,593)
        label(f'{np.degrees(x[f,5]):.1f} deg',900,664,1.7)
        label('SIMULATION   /   120 Hz',900,803)
        p.stdin.write(im.tobytes())
    p.stdin.close();assert p.wait()==0
    subprocess.run(['bash',d.parent/'2026-12-29-world/code/conform.sh',out/'normal.mp4',out/'slow.mp4'],check=True)
if __name__=='__main__':run()
