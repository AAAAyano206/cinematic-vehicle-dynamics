// SI. Full-window two-body model. No pose target, time handoff or scripted impulse.
#include <cmath>
#include <algorithm>
#include <array>
using namespace std;
struct V{
 double x=0,y=0,z=0;
 V operator+(V a)const{return{x+a.x,y+a.y,z+a.z};}
 V operator-(V a)const{return{x-a.x,y-a.y,z-a.z};}
 V operator*(double a)const{return{x*a,y*a,z*a};}
 double dot(V a)const{return x*a.x+y*a.y+z*a.z;}
 V cross(V a)const{return{y*a.z-z*a.y,z*a.x-x*a.z,x*a.y-y*a.x};}
 double norm()const{return sqrt(dot(*this));}
 V unit()const{return *this*(1/max(norm(),1e-12));}
};
const V Z={0,0,1},grav={0,0,-9.81};
struct R{
 V x,y,z;
 V operator()(V v)const{return x*v.x+y*v.y+z*v.z;}
 V local(V v)const{return{x.dot(v),y.dot(v),z.dot(v)};}
 void advance(V w,double dt){
  auto turn=[&](V a){V b=w.cross(a);return a+(b+w.cross(b)*(.5*dt))*dt;};
  x=turn(x).unit();z=x.cross(turn(y)).unit();y=z.cross(x);
 }
};
R rot(double yaw,double p=0,double r=0){
 double c=cos(yaw),s=sin(yaw),a=cos(p),b=sin(p),u=cos(r),v=sin(r);
 return {{c*a,s*a,b},{-c*b*v-s*u,-s*b*v+c*u,a*v},{-c*b*u+s*v,-s*b*u-c*v,a*u}};
}
double drag(double d,double vel,double k,double c,double fade=.015){
 return d>0?max(0.,k*d-c*vel*min(1.,d/fade)):0;
}
V friction(V v,double fn,double mu){v.z=0;return v*(-mu*fn/max(.35,v.norm()));}
struct Wheel{V p,v;double phase,rate;};
// Shared 96 by 5 unspun envelope. Phase rotates the material, not its hull.
V bottom(R a,V n,const V* ring){
 double u=a.x.dot(n),v=a.z.dot(n);
 double theta=atan2(-v,-u)*(96/(2*M_PI));
 int j=(int(round(theta))+96)%96;
 V point;double lowest=1e5;
 for(int k=0;k<5;k++){
  V b=a(ring[5*j+k]);double h=b.dot(n);
  if(h<lowest){lowest=h;point=b;}
 }
 return point;
}

struct Car{
 V p,vel,L,w,F,T;R a;Wheel wheels[4];double roof[16]={}; V armSet[4];
 V I={560,1810,2050};
 double peak[6]={}, yaw=0,roll=0,steer=0,damage=0;
 void init(const double* z,V velocity,const V* hub,double wz){
  p={z[0],z[1],z[2]+.56};vel=velocity;a=rot(z[3],z[4],z[5]);w={0,0,wz};L=Z*(wz*I.z);
  for(int j=0;j<4;j++)wheels[j]={p+a(hub[j]),vel+w.cross(a(hub[j])),0,vel.norm()/.322};
 }
 void apply(V r,V f){F=F+f;T=T+r.cross(f);}
 void forces(const double* par,const V* ring,const V* hub,const V* normal,const double* bounds,
             int faces,const V* nodes,double dt,double cmd,double throttle,int other,double* duty){
  const double mw=par[0],mb=1550-4*mw,k=par[1],cs=par[2],arm=par[3],trip=par[4],mu=par[5],yield=par[6];
  F=grav*mb-vel*(.41*vel.norm());T={};
  steer=cmd;
  V low=bottom(a,Z,ring);
  double onRoad=0;
  for(int j=0;j<4;j++){
   Wheel &h=wheels[j];V r=h.p-p;
   V e=a.local(r)-hub[j],v=a.local(h.v-vel-w.cross(r));
   double preload=mb*9.81*(j<2?1.28:1.47)/5.5;
   double stop=drag(e.z-.095,v.z*-1,1800000,9000)-drag(-e.z-.105,v.z,850000,7000);
   // Yield in-plane suspension links only. Store the unloaded rest offset.
   V bend={e.x-armSet[j].x,e.y-armSet[j].y,0};
   if(par[12]>0){
    double inc=max(0.,(bend.norm()*arm-par[12]-360000*armSet[j].norm())/(arm+360000));
    armSet[j]=armSet[j]+bend.unit()*inc;
    bend=bend-bend.unit()*inc;
   }
   // Hardening bush travel, radial displacement measured from the actual carrier.
   V lateral={e.x,e.y,0},dir=lateral.unit();
   double bump=drag(lateral.norm()-.105,-dir.dot(v),par[15],par[15]>0?8800:0.);
   if(par[30]>0)bump+=drag(lateral.norm()-.064,-dir.dot(v),par[30],13000,.012);
   V spring=a(dir)*bump+a({arm*bend.x+4800*v.x,arm*bend.y+4800*v.y,preload+k*e.z+cs*v.z+stop});
   apply(r,spring);
   V fw=grav*mw-spring;
   double load=drag(-h.p.z-low.z,h.v.z+w.cross(low).z,285000,3400);
   onRoad+=load;
   V tirevel=h.v+w.cross(low),forward=V{a.x.x,a.x.y,0}.unit(),side=Z.cross(forward);
   double upright=clamp(a.z.z,0.,1.);
   double speed=tirevel.dot(forward);
   double turn=j<2?steer:0.;
   V along=forward*cos(turn)+side*sin(turn),across=Z.cross(along);
   double lat=across.dot(tirevel);
   double corner=(j<2?52000.:56000.)/max(4.,abs(speed));
   double C=other && par[24]>0?(j<2?par[24]:par[25]):(j<2?par[20]:par[21]); double grip=par[26+other]; double demand=-(C*corner*upright+3000*(1-upright))*lat;
   double Fy=load>0?grip*load*tanh(demand/(grip*load)):0;
   double drive=load>0 && j>=2 ? min(.45*load,throttle*4675.)*upright:0.;
   // Brake on the side that opposes excess yaw, never an external pose servo.
   double error=w.z-cmd*max(0.,vel.dot(forward))/2.75;
   double brake=clamp(-error*hub[j].y*par[22],0.,.68)*load*upright;
   drive-=brake*clamp(speed,-1.,1.);
   V road=Z*load+along*(drive-(.010+.55*(1-upright))*load*clamp(speed,-1.,1.))+across*Fy;
   fw=fw+road; T=T+low.cross(road);
   if(load>0)h.rate+=dt*24*(speed/.322-h.rate);
   if(trip>0 && abs(h.p.x-63.913088)<1.8 && abs(h.p.y+.495379)<1.8 && h.p.z<.86){
    double gap=-1e4;V n,pt;
    for(int m=0;m<faces;m++){
     V offset=bottom(a,normal[m],ring);
     double dist=(h.p+offset).dot(normal[m])-bounds[m];
     if(dist>gap){gap=dist;n=normal[m];pt=offset;}
     if(gap>0)break;
    }
    if(gap<0){
     double force=drag(-gap,(h.v+w.cross(pt)).dot(n),trip,par[7]);
     // A separate progressive rim stop acts only after sidewall crush.
     if(par[13]>0)force+=drag(-gap-.046,(h.v+w.cross(pt)).dot(n),par[13],17000,.02);
     // Progressive tyre bottom-out before the undeformable alloy radius.
     if(par[14]>0)force+=drag(-gap-.064,(h.v+w.cross(pt)).dot(n),par[14],13500,.01);
     if(par[28]>0)force+=drag(-gap-.092,(h.v+w.cross(pt)).dot(n),par[28],34000,.008);
     // Normal-only inelastic velocity bound. Cancel closing speed without
     // converting the position residual to rebound velocity.
     if(par[32]>0 && -gap>par[32]-.012){
      double vn=(h.v+w.cross(pt)).dot(n);
      V jt=a.local(pt.cross(n));
      double inv=1/mw+jt.x*jt.x/I.x+jt.y*jt.y/I.y+jt.z*jt.z/I.z;
      double allow=max(0.,gap+par[32])/dt;
      force=max(force,(-allow-vn)/(dt*inv));
     }
     fw=fw+n*force;T=T+pt.cross(n*force);
     peak[0]=max(peak[0],force);peak[4]=max(peak[4],-gap);
    }
   }
   h.v=h.v+fw*(dt/mw);h.p=h.p+h.v*dt;h.phase+=dt*h.rate;
  }
  double top=0,belly=0;
  for(double x:{-1.92,1.96})for(double y:{-.93,.93})for(double z:{-.28,.09}){
   V r=a({x,y,z}),v=vel+w.cross(r);double g=-p.z-r.z;
   if(g>0){double fn=drag(g,v.z,par[8],21000);belly+=fn;apply(r,Z*fn+friction(v,fn,.31));peak[5]=max(peak[5],g);}
  }

  for(int j=0;j<16;j++){
   V r=a(nodes[j]-Z*roof[j]);double g=-p.z-r.z,proj=-a.z.z;
   if(g<=0)continue;
   const double kr=par[9],hard=170000;
   if(proj>.25){
    double inc=clamp((kr*g-yield-hard*roof[j])/(kr*proj+hard),0.,.20-roof[j]);
    roof[j]+=inc;r=r-a.z*inc;g-=proj*inc;
   }
   V v=vel+w.cross(r);
   double fn=drag(g,v.z,kr,par[10])*.25;top+=fn;
   apply(r,Z*fn+friction(v,fn,mu));
  }
  if(par[23]>0 && a.z.z<0){
   // Windshield header / scuttle and rear deck stops provide pitch support.
   for(double x:{-1.37,.74})for(double y:{-.65,.65}){
    V r=a({x,y,x>0?.60+par[29]:.56}),v=vel+w.cross(r);
    double fn=drag(-p.z-r.z,v.z,par[23],18000);
    belly+=fn;apply(r,Z*fn+friction(v,fn,mu));
   }
  }
  duty[0]+=(top>0);duty[1]+=top*dt;
  peak[1]=max(peak[1],top);peak[2]=max(peak[2],belly);
 }
 void advance(double dt,double mb){
  vel=vel+F*(dt/mb);p=p+vel*dt;L=L+T*dt;
  V local=a.local(L);w=a({local.x/I.x,local.y/I.y,local.z/I.z});a.advance(w,dt);
 }
 void sample(double* d,double* mount,double* cap,const V* hub){
  d[0]=p.x;d[1]=p.y;d[2]=p.z-.56;
  yaw+=remainder(atan2(a.x.y,a.x.x)-yaw,2*M_PI);roll+=remainder(atan2(a.y.z,a.z.z)-roll,2*M_PI);
  d[3]=yaw;d[4]=asin(clamp(a.x.z,-1.,1.));d[5]=roll;
  for(int j=0;j<4;j++){
   d[6+j]=wheels[j].phase;V e=a.local(wheels[j].p-p)-hub[j];
   mount[j*3]=e.x;mount[j*3+1]=e.y;mount[j*3+2]=e.z;
  }
  for(int j=0;j<16;j++)cap[j]=roof[j];
 }
};
double collision(Car &A,Car &B,const double* par){
 V delta=A.p-B.p;
 if(!par[11] || delta.norm()>5.5)return 0;
 double overlap=1e5;V axis;
 auto radius=[](R h,V n){return 2.125*abs(n.dot(h.x))+.84*abs(n.dot(h.y))+.365*abs(n.dot(h.z))+.094;};
 auto test=[&](V n){
  if(n.norm()<1.e-6)return;
  n=n.unit();double d=delta.dot(n),pen=radius(A.a,n)+radius(B.a,n)-abs(d);
  if(pen<overlap){overlap=pen;axis=n*(d<0?-1.:1.);}
 };
 for(V x:{A.a.x,A.a.y,A.a.z}){test(x);for(V y:{B.a.x,B.a.y,B.a.z})test(x.cross(y));}
 for(V y:{B.a.x,B.a.y,B.a.z})test(y);
 if(overlap<=0)return 0;
 // Use projected witness of the more oblique body, not the two centroids.
 V r=delta*(-.5),rb=r*(-1);
 if(par[19]>0) {
   auto witness=[&](R m,V n){
    auto sign=[](double d){return tanh(d/.038);};
    return m.x*(2.125*sign(n.dot(m.x)))+m.y*(.84*sign(n.dot(m.y)))+m.z*(.365*sign(n.dot(m.z)))+n*.094;
   };
   V u=A.p+witness(A.a,axis*(-1)),v=B.p+witness(B.a,axis);
   double t=.5+.5*tanh(25*(abs(B.a.x.dot(axis))-abs(A.a.x.dot(axis))));
   V cp=u*(1-t)+v*t;
   r=r*(1-par[19])+(cp-A.p)*par[19];rb=r+delta;
 }
 V dv=A.vel+A.w.cross(r)-B.vel-B.w.cross(rb);
 double vn=dv.dot(axis);
 double fn=drag(overlap,vn,par[16],par[17]);
 V tang=dv-axis*vn;
 V f=axis*fn-tang*(par[18]*fn/max(.5,tang.norm()));
 A.apply(r,f);B.apply(rb,f*(-1));
 if(A.a.local(r).y>.45 && abs(A.a.z.z)>.85 && fn>0 && (par[19]==0 || (abs(A.a.local(r).x+.95)<.86 && A.a.z.z>.9)))
  A.damage=max(A.damage,min(.13,max(0.,(overlap-.012)*.46)));
 return fn;
}
extern "C" void pairrun(const double* init,const double* cmd,const double* par,const V* ring,const V* hub,
 const V* normal,const double* bounds,const V* nodes,int faces,int sub,double* out,double* duty){
 double dt=1./(1200*sub);Car cars[2];
 for(int n=0;n<2;n++){
  auto z=init+10*n;cars[n].init(z,{z[6],z[7],z[8]},hub,z[9]);
 }
 for(int step=0;step<4800*sub;step++){
  int i=step/sub,frame=i/10;double* d=out+frame*104;
  for(int n=0;n<2;n++){
   auto &c=cars[n];
   if(step%(10*sub)==0){
    c.sample(d+n*10,d+28+n*12,d+52+n*16,hub);
    if(!n){d[20]=c.damage;for(int k=0;k<4;k++)d[21+k]=*max_element(c.roof+4*k,c.roof+4*k+4);}
   }
   double delta=cmd[i*4+n*2],drive=cmd[i*4+n*2+1];
   c.forces(par,ring,hub,normal,bounds,faces,nodes,dt,delta,drive,n,duty+frame*6+n*3);
  }
  double fn=collision(cars[0],cars[1],par);
  for(int n=0;n<2;n++){
   Car &c=cars[n];c.peak[3]=max(c.peak[3],fn);
   duty[frame*6+3*n+2]+=fn*dt;
   c.advance(dt,1550-4*par[0]);
   if((step+1)%(10*sub)==0){
    double* l=d+84+10*n;
    for(int j=0;j<6;j++){l[j]=c.peak[j];c.peak[j]=0;}
    l[6]=c.vel.x;l[7]=c.vel.y;l[8]=c.vel.z;l[9]=c.w.norm();
   }
  }
  d[25]=d[87];d[26]=d[84];d[27]=d[85];
 }
}
