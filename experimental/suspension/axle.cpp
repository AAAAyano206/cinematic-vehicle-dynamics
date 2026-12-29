// SI. A is a sprung body with four inertial uprights. B uses planar
// increments about its free-driving solution, with reciprocal contact.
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
extern "C" void integrate(const double* ref,const double* par,const V* ring,const V* hub,
 const V* normal,const double* bounds,int faces,int sub,double* out,double* duty){
 const double dt=1./(1200*sub),mw=par[0],mb=1550-4*mw,k=par[1],cs=par[2],arm=par[3],trip=par[4],mu=par[5],yield=par[6];
 constexpr int start=1770;
 auto initial=ref+start*28;
 V p={initial[0],initial[1],initial[2]+.56};
 auto slope=[&](int j){return 600*(initial[j+28]-initial[j-28]);};
 V vel={slope(0),slope(1),slope(2)};
 R a=rot(initial[3],initial[4],initial[5]);
 V I={560,1810,2050};
 V L=a({slope(5)*I.x,-slope(4)*I.y,slope(3)*I.z});
 V w={slope(5),-slope(4),slope(3)};
 Wheel wheels[4];double roof[4]={}; V armSet[4];
 for(int j=0;j<4;j++)wheels[j]={p+a(hub[j]),vel+w.cross(a(hub[j])),initial[6+j],slope(6+j)};
 V bp,bv; double byaw=0,bspin=0;
 double peak[6]={},yaw=initial[3],roll=initial[5];
 for(int step=0;step<(4800-start)*sub;step++){
  int i=start+step/sub;
  const double* q=ref+i*28;
  auto interp=[&](int j){return q[j]+(q[j+28]-q[j])*(double(step%sub)/sub);};
  V b={interp(10)+bp.x,interp(11)+bp.y,.56+interp(12)};
  R br=rot(interp(13)+byaw,interp(14),interp(15));
  if(step%(10*sub)==0){
   double* d=out+(i/10)*52;
   for(int j=0;j<28;j++)d[j]=q[j];
   d[0]=p.x;d[1]=p.y;d[2]=p.z-.56;
   yaw+=remainder(atan2(a.x.y,a.x.x)-yaw,2*M_PI);roll+=remainder(atan2(a.y.z,a.z.z)-roll,2*M_PI);
   d[3]=yaw;d[4]=asin(clamp(a.x.z,-1.,1.));d[5]=roll;
   d[10]=b.x;d[11]=b.y;d[13]+=byaw;
   for(int j=0;j<4;j++){
    d[6+j]=wheels[j].phase;d[21+j]=roof[j];
    V e=a.local(wheels[j].p-p)-hub[j];d[28+j*3]=e.x;d[29+j*3]=e.y;d[30+j*3]=e.z;
   }
  }
  V F=grav*mb,T;
  auto apply=[&](V r,V f){F=F+f;T=T+r.cross(f);};
  V local=a.local(L);w=a({local.x/I.x,local.y/I.y,local.z/I.z});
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
   V spring=a({arm*bend.x+4800*v.x,arm*bend.y+4800*v.y,preload+k*e.z+cs*v.z+stop});
   apply(r,spring);
   V fw=grav*mw-spring;
   double load=drag(-h.p.z-low.z,h.v.z+w.cross(low).z,285000,3400);
   onRoad+=load;
   V tirevel=h.v+w.cross(low),forward=V{a.x.x,a.x.y,0}.unit(),side=Z.cross(forward);
   double upright=clamp(a.z.z,0.,1.);
   double speed=tirevel.dot(forward);
   V road=Z*load-forward*((.018+.55*(1-upright))*load*clamp(speed,-1.,1.))
        -side*clamp(3300*tirevel.dot(side),-.88*load,.88*load);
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
  for(int j=0;j<4;j++){
   V r=a({j<2?-1.10:.53,j%2?-.61:.61,(j<2?.81:.86)-roof[j]});
   double g=-p.z-r.z,proj=-a.z.z;
   if(g<=0)continue;
   const double kr=par[9],hard=170000;
   if(proj>.25){
    double inc=clamp((kr*g-yield-hard*roof[j])/(kr*proj+hard),0.,.27-roof[j]);
    roof[j]+=inc;r=r-a.z*inc;g-=proj*inc;
   }
   V v=vel+w.cross(r);
   double fn=drag(g,v.z,kr,par[10]);top+=fn;
   apply(r,Z*fn+friction(v,fn,mu));
  }
  duty[(i/10)*3]+=(top>0);duty[(i/10)*3+1]+=top*dt;
  peak[1]=max(peak[1],top);peak[2]=max(peak[2],belly);
  // Intersect oriented 3-D body envelopes on all box axes (SAT).
  V delta=p-b;
  if(par[11]>0 && delta.norm()<5.2){
   double overlap=1e5;V axis;
   auto radius=[](R h,V n){return 2.18*abs(n.dot(h.x))+.92*abs(n.dot(h.y))+.46*abs(n.dot(h.z));};
   auto test=[&](V n){
    if(n.norm()<1.e-6)return;
    n=n.unit();double d=delta.dot(n),pen=radius(a,n)+radius(br,n)-abs(d);
    if(pen<overlap){overlap=pen;axis=n*(d<0?-1.:1.);}
   };
   for(V x:{a.x,a.y,a.z}){test(x);for(V y:{br.x,br.y,br.z})test(x.cross(y));}
   for(V y:{br.x,br.y,br.z})test(y);
   if(overlap>0){
    V r=delta*(-.5),rb=r*(-1);
    V vb=V{q[38]-q[10],q[39]-q[11],q[40]-q[12]}*1200+bv+Z.cross(rb)*((q[41]-q[13])*1200+bspin);
    double fn=drag(overlap,(vel+w.cross(r)-vb).dot(axis),900000,17000);
    duty[(i/10)*3+2]+=fn*dt;
    V f=axis*fn;apply(r,f);bv=bv-V{f.x,f.y,0}*(dt/1550);
    bspin-=dt*rb.cross(f).z/2390;peak[3]=max(peak[3],fn);
   }
  }
  bp=bp+bv*dt;byaw+=bspin*dt;bspin*=exp(-1.2*dt);
  vel=vel+F*(dt/mb);p=p+vel*dt;
  L=L+T*dt;local=a.local(L);a.advance(a({local.x/I.x,local.y/I.y,local.z/I.z}),dt);
  if((step+1)%(10*sub)==0){
   double *d=out+(i/10)*52;
   for(int j=0;j<6;j++){d[40+j]=peak[j];peak[j]=0;}
   d[26]=d[40];d[27]=d[41];d[46]=top;d[47]=onRoad;d[48]=vel.x;d[49]=vel.y;d[50]=vel.z;d[51]=w.norm();
  }
 }
}
