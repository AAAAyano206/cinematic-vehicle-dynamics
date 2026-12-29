"""Side-by-side uncut motion and load history. The magnifier samples the lower middle."""
from pathlib import Path
import numpy as np,cv2 as c,sys,subprocess as sp
c.setNumThreads(1)
d=Path(sys.argv[1]);src=Path(__file__).parent
pulse=np.loadtxt(src/'pulse.csv',delimiter=',',skiprows=1)[::10]
clips=[c.VideoCapture(str(d/(k+'.mp4')),c.CAP_FFMPEG,[c.CAP_PROP_N_THREADS,2])for k in sys.argv[2:5]]
p=sp.Popen(['ffmpeg','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s','1280x720','-r','120','-i','-','-c:v','libx264','-crf','16','-preset','veryfast','-pix_fmt','yuv420p','-threads','3','-movflags','faststart','-y',str(d/((sys.argv[5] if len(sys.argv)>5 else 'pulse')+'.mp4'))],stdin=sp.PIPE)
teal=(182,223,123);amber=(68,159,247);white=(235,232,228)
def text(frame,x,y,v,ink=white,k=.52):
 c.putText(frame,v,(x,y),c.FONT_HERSHEY_SIMPLEX,k,(16,14,11),4,c.LINE_AA)
 c.putText(frame,v,(x,y),c.FONT_HERSHEY_SIMPLEX,k,ink,1,c.LINE_AA)
for i,(t,z,s,f,*_) in enumerate(pulse[:480]):
 tiles=[]
 for clip,label in zip(clips,['01   SPRUNG CONTACT','02   REAR  /  SAME TIME','03   SIDE  /  RIGID CONTACT']):
    ok,frame=clip.read();assert ok
    a=c.resize(frame,(640,360),interpolation=c.INTER_AREA)
    text(a,20,30,label);tiles.append(a)
    if len(tiles)==1:crop=frame[282:458,458:810]
 h=np.full((360,640,3),[29,23,21],np.uint8)
 h[48:224,16:368]=crop
 text(h,16,29,f'04   CONTACT DETAIL    /    {t:05.3f} s     F{i:03d}')
 text(h,392,80,'LOAD    kN',amber);text(h,392,113,f'{f/1000:05.1f}',white,.92)
 text(h,392,161,'BOTH PADS    mm',teal);text(h,392,196,f'{s*1000:05.1f}',white,.92)
 lo,hi=184,248
 c.line(h,(16,320),(617,320),(80,74,67),1)
 for idx,mx,ink in [(2,.21,teal),(3,100000.,amber)]:
    pts=np.int32([[16+(j-lo)*601/(hi-lo),320-pulse[j,idx]*81/mx]for j in range(lo,hi+1)])
    c.polylines(h,[pts],False,ink,2,c.LINE_AA)
 x=int(16+np.clip((i-lo)/(hi-lo),0,1)*601);c.line(h,(x,232),(x,324),white,1)
 text(h,16,346,'F184     /     1.53 s',white,.42);text(h,489,346,'F248   /   2.07 s',white,.42)
 out=np.vstack([np.hstack(tiles[:2]),np.hstack([tiles[2],h])])
 if i==211:c.imwrite(str(d/((sys.argv[5] if len(sys.argv)>5 else 'pulse')+'.jpg')),out)
 p.stdin.write(out.tobytes())
p.stdin.close();assert p.wait()==0
