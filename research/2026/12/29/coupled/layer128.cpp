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

// A row constrains a single relative normal velocity. The gap and normal are
// held for one kick; projected accumulated impulses couple all rows on a car.
struct WheelConstraint {
 Wheel* wheel=nullptr;
 V normal, bodyMoment;
 double invMass=0, impulse=0, softness=0, target=0;
 int kind=0, wheelIndex=0;
};
constexpr double rimHalfWidth=.083;
constexpr int auditFields=8;
thread_local double wheelAudit[8][auditFields]={};

V rimSupport(V axle,V n,double radius){
 const double axial=axle.dot(n);
 V radial=n-axle*axial;
 // Use the cap midpoint for a purely radial direction.
 const double edge=abs(axial)>1.e-9?copysign(rimHalfWidth,axial):0.;
 return radial.unit()*(-radius)-axle*edge;
}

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

// A2_ROOF_NETWORK_V1. SI units; 16 massless axial support sites on a 4x4 roof frame.
struct RoofContact {
 static constexpr int sites=16, fields=16;
 double elastic[sites]={}, frame[sites][fields]={};
 double previous_total[sites]={};

 void start_frame(const double* permanent) {
  for(int i=0;i<sites;i++){
   for(double& value:frame[i])value=0;
   frame[i][2]=permanent[i];
  }
 }

 template<class Apply>
 double ground(V position,R pose,V velocity,V omega,const V* nodes,double* permanent,
               double dt,double top_k,double top_c,double yield,double mu,Apply apply_net) {
  const double contact_k=.25*max(0.,top_k), projection=max(0.,-pose.z.z);
  double old_p[sites],old_q[sites],q[sites],gap[sites],contact[sites];
  double col[sites],y0[sites],damp[sites],diag[sites],edge[sites][4]={};
  int peer[sites][4]={};
  constexpr double cap=.20, hard=42500.;
  const int di[4]={-4,4,-1,1};
  bool engaged=false;
  for(int i=0;i<sites;i++){
   const int x=i/4,y=i%4;
   const bool rail=y==0 || y==3,header=x==0 || x==3;
   const bool connected[4]={x>0,x<3,y>0,y<3};
   const double attachment=1.+.18*rail+.12*header;
   col[i]=2.8*contact_k*attachment;
   y0[i]=.25*max(0.,yield)*attachment;
   damp[i]=.045*max(0.,top_c)*attachment;
   diag[i]=col[i]+damp[i]/dt;
   for(int d=0;d<4;d++)if(connected[d]){
    peer[i][d]=i+di[d];
    edge[i][d]=contact_k*(d<2 ? (rail?1.20:.65) : (header?.95:.45));
    diag[i]+=edge[i][d];
   }
   old_p[i]=permanent[i];old_q[i]=q[i]=elastic[i];
   // Uncompressed surface clearance, with any pre-existing set retained.
   gap[i]=-(position+pose(nodes[i]-Z*old_p[i])).z;
   // Lag the contact velocity one substep. On unloading the contact softens,
   // never pulls. If the normal vanishes, this site cannot create plastic set.
   V arm=pose(nodes[i]-Z*previous_total[i]);
   const double approach=-(velocity+omega.cross(arm)).z;
   const double alpha=max(0.,top_c)/55000.;
   contact[i]=contact_k*clamp(1.+alpha*approach,.015,4.);
   engaged|=(gap[i]>0 || old_q[i]>1e-10);
  }
  auto record=[&](int i,V force,double column,double beam,double damper,double error,
                  double compression,double work){
   auto& row=frame[i];
   row[0]=max(row[0],force.z);row[1]+=force.z*dt;
   row[3]=permanent[i];row[4]=q[i];row[5]=permanent[i]+q[i];
   row[6]=force.z;row[7]=force.x;row[8]=force.y;
   row[9]=column;row[10]=beam;row[11]=damper;
   row[12]=max(row[12],error);row[13]=max(0.,compression);
   if(force.z>0)row[14]+=dt;
   row[15]+=work;
  };
  if(contact_k<=0 || !engaged){
   for(int i=0;i<sites;i++){
    q[i]=elastic[i]=0.;previous_total[i]=permanent[i];
    record(i,{},0.,0.,0.,0.,0.,0.);
   }
   return 0;
  }

  // Solve the massless roof in its inward axis. A symmetric grid transfers
  // axial force to neighbors. The dashpot is implicit, giving predictable
  // unloading without integrating a stiff, uncalibrated roof mass.

  for(int sweep=0;sweep<24;sweep++){
   double largest=0.;
   for(int i=0;i<sites;i++){
    const double projected_k=projection*projection*contact[i];
    double rhs=damp[i]/dt*old_q[i];
    for(int d=0;d<4;d++)rhs+=edge[i][d]*q[peer[i][d]];
    double u=rhs/diag[i],new_p=old_p[i];
    if(projection>0 && gap[i]>projection*u){
     const double drive=projection*contact[i]*gap[i];
     u=(rhs+drive)/(diag[i]+projected_k);
     // The compression column yields against an independent hardening state.
     // Each iterate uses the substep's old permanent set, not the last iterate.
     if(col[i]*u>y0[i]+hard*old_p[i] && old_p[i]<cap){
      u=(rhs+drive+projected_k*(old_p[i]+y0[i]/hard))/
        (diag[i]+projected_k*(1.+col[i]/hard));
      new_p=(col[i]*u-y0[i])/hard;
      if(new_p>cap){
       new_p=cap;
       u=(rhs+projection*contact[i]*(gap[i]-projection*(cap-old_p[i])))/
         (diag[i]+projected_k);
      }
      new_p=clamp(new_p,old_p[i],cap);
     }
    }
    largest=max(largest,abs(u-q[i]));
    q[i]=u;permanent[i]=new_p;
   }
   if(largest<1e-11)break;
  }

  double top=0.;
  for(int i=0;i<sites;i++){
   elastic[i]=q[i];
   const double total=permanent[i]+q[i];
   const V arm=pose(nodes[i]-Z*total);
   const double penetration=-(position+arm).z;
   const double normal=contact[i]*max(0.,penetration);
   const V material_velocity=velocity+omega.cross(arm)-pose.z*((total-previous_total[i])/dt);
   previous_total[i]=total;
   const V force=Z*normal+friction(material_velocity,normal,mu);

   double beam=0.;
   for(int d=0;d<4;d++)beam+=edge[i][d]*(q[i]-q[peer[i][d]]);
   const double column=col[i]*q[i],damper=damp[i]*(q[i]-old_q[i])/dt;
   const double residual=abs(projection*normal-column-beam-damper);
   const double plastic_work=(permanent[i]-old_p[i])*(y0[i]+.5*hard*(permanent[i]+old_p[i]));
   record(i,force,column,beam,damper,residual,penetration,plastic_work);

   // Static plane receives -force; for the massless frame the same external
   // resultant and moment act on the chassis, once, at the deformed arm.
   apply_net(arm,force);
   top+=normal;
  }
  return top;
 }
};

thread_local bool in_refinement=false;
struct Car{
 V p,vel,L,w,F,T;R a;Wheel wheels[4];double roof[16]={}; RoofContact roof_contact; V armSet[4];
 V I={560,1810,2050};
 double peak[6]={}, curbForce[4]={}, yaw=0,roll=0,steer=0,damage=0;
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
   curbForce[j]=0.;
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
   double brake=clamp(-error*hub[j].y*(other && p.x>66.3 ? 1.55 : par[22]),0.,.68)*load*upright;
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
     if(par[28]>0 && par[32]>=0)force+=drag(-gap-.092,(h.v+w.cross(pt)).dot(n),par[28],34000,.008);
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
     curbForce[j]=force;
     peak[0]=max(peak[0],force);peak[4]=max(peak[4],-gap);
    }
   }
   h.v=h.v+fw*(dt/mw);
   if(par[30]>=0 && par[32]>=0){h.p=h.p+h.v*dt;h.phase+=dt*h.rate;}
  }
  double top=0,belly=0;
  for(double x:{-1.92,1.96})for(double y:{-.93,.93})for(double z:{-.28,.09}){
   V r=a({x,y,z}),v=vel+w.cross(r);double g=-p.z-r.z;
   if(g>0){double fn=drag(g,v.z,par[8],21000);belly+=fn;apply(r,Z*fn+friction(v,fn,.31));peak[5]=max(peak[5],g);}
  }

  top=roof_contact.ground(p,a,vel,w,nodes,roof,dt,par[9],par[10],yield,mu,
      [this](V arm,V force){apply(arm,force);});
  if(par[23]>0 && a.z.z<0){
   // Scan-derived symmetric section approximation. Elastic cowl spring
   // with unilateral dissipation. This load is a shell load, never a roof vote.
   const V sills[]={{-1.37,0.65,0.694876850},{0.34,0.45,0.759516776},{0.42,0.45,0.746984899},{0.5,0.45,0.727996409},{0.59,0.65,0.598944366},{0.74,0.65,0.532920182}};
   for(V sill:sills)for(double sign:{-1.,1.}){
    sill.y=sign*abs(sill.y);
    V r=a(sill),v=vel+w.cross(r);
    const double k=par[23]*(sill.x>0?.33:.8);
    const double fn=drag(-p.z-r.z,v.z,k,.7*sqrt(k*160.),.006);
    belly+=fn;apply(r,Z*fn+friction(v,fn,mu));
   }
  }
  if(top>0 && in_refinement) throw 1;
  duty[0]+=(top>0);duty[1]+=top*dt;
  peak[1]=max(peak[1],top);peak[2]=max(peak[2],belly);
 }
 void advance(double dt,double mb){
  vel=vel+F*(dt/mb);p=p+vel*dt;L=L+T*dt;
  V local=a.local(L);w=a({local.x/I.x,local.y/I.y,local.z/I.z});a.advance(w,dt);
 }
 V inverseInertia(V x)const{
  V q=a.local(x);return a({q.x/I.x,q.y/I.y,q.z/I.z});
 }
 // Separate force kick and position drift so contacts and links change the
 // velocities used by this very step. No wheel coordinate is projected.
 void constrainedAdvance(double dt,const double* par,const V* hub,
                         const V* normal,const double* bounds,int faces,int car){
  const double mw=par[0],mb=1550-4*mw;
  const double wheelInv=1/mw, bodyInv=1/mb;
  vel=vel+F*(dt/mb);
  L=L+T*dt;
  w=inverseInertia(L);
  WheelConstraint rows[28];int count=0;
  double curbImpulse[4]={};
  auto add=[&](int j,V n,double gap,V lever,bool link,int kind,bool rigid=false){
   const V moment=lever.cross(n);
   const double inv=wheelInv+(link?bodyInv:0.)+moment.dot(inverseInertia(moment));
   const double k=rigid?0.:(link?-par[15]:-par[14]);
   double target=gap>=0?-gap/dt:min(.35,-.12*gap/dt);
   double softness=0.;
   if(k>0){
    // Implicit Kelvin–Voigt contact at the velocity solve. The same compliant
    // row pushes back on the body and wheel before either center advances.
    double damping=1.30*sqrt(k/inv);
    if(kind==2){
     // Apply the dissipative layer only to compressing rubber. On separation
     // the unilateral inequality clips any tension. Keep both rigid stops.
     const double closing=-(wheels[j].v.dot(n)+moment.dot(w));
     const double u=clamp(-gap/par[28],0.,1.);
     damping*=par[29]*(.30+.70*u)*(closing>0.?1.:.25);
    }
    const double implicit=damping+k*dt;
    if(gap<0)target=-k*gap/implicit;
    softness=1./(dt*implicit);
   }
   rows[count++]={&wheels[j],n,moment,inv,0.,softness,target,kind,j};
  };
  for(int j=0;j<4;j++){
   Wheel& h=wheels[j];
   const V r=h.p-p, offset=a.local(r)-hub[j];
   const V planar={offset.x,offset.y,0.};
   const double radial=planar.norm();
   double* audit=wheelAudit[car*4+j];
   audit[4]=max(audit[4],offset.norm());
   audit[5]=max(audit[5],radial);
   if(par[30]<0){
    if(radial>1.e-9)
     add(j,a(planar*(-1/radial)),-par[30]-radial,r,true,0);
    add(j,a.z*(-1),.145-offset.z,r,true,0);
    add(j,a.z,.140+offset.z,r,true,0);
   }
   if(par[32]<0){
    const double radius=-par[32];
    const V road=rimSupport(a.y,Z,radius);
    add(j,Z,(h.p+road).z-.0008,road,false,1);
    add(j,Z,(h.p+road).z-.00015,road,false,1,true);
    if(par[4]>0 && abs(h.p.x-63.913088)<1.8 && abs(h.p.y+.495379)<1.8 && h.p.z<.92){
     double gap=-1.e10;V n,pt;
     for(int k=0;k<faces;k++){
      const V s=rimSupport(a.y,normal[k],radius);
      const double g=(h.p+s).dot(normal[k])-bounds[k];
      if(g>gap){gap=g;n=normal[k];pt=s;}
     }
     audit[6]=max(audit[6],-gap);
     // Offset represents residual compressed rubber in front of the rigid
     // hoop. par[28] is unused by the old progressive stop in this branch.
     add(j,n,gap-par[28],pt,false,2);
     add(j,n,gap-.00015,pt,false,2,true);
    }
   }
  }
  for(int iter=0;iter<8;iter++)for(int k=0;k<count;k++){
   auto &row=rows[k];
   const bool link=row.kind==0;
   const double current=row.normal.dot(row.wheel->v)-(link?row.normal.dot(vel):0.)
        +(link?-1.:1.)*row.bodyMoment.dot(w);
   const double next=max(0.,row.impulse+
       (row.target-current-row.softness*row.impulse)/(row.invMass+row.softness));
   const double change=next-row.impulse;
   if(change==0)continue;
   row.impulse=next;
   const V impulse=row.normal*change;
   row.wheel->v=row.wheel->v+impulse*wheelInv;
   if(link)vel=vel-impulse*bodyInv;
   L=L+row.bodyMoment*((link?-1.:1.)*change);
   w=inverseInertia(L);
  }
  for(int k=0;k<count;k++){
   const auto &row=rows[k];
   double* audit=wheelAudit[car*4+row.wheelIndex];
   if(row.kind==0){
    audit[0]+=row.impulse;
    audit[1]=max(audit[1],row.impulse/dt);
   }else{
    audit[2+row.kind-1]+=row.impulse;
    if(row.kind==2)curbImpulse[row.wheelIndex]+=row.impulse;
   }
  }
  for(int j=0;j<4;j++){
   Wheel& h=wheels[j];
   wheelAudit[car*4+j][7]=max(wheelAudit[car*4+j][7],(h.v-vel-w.cross(h.p-p)).norm());
   peak[0]=max(peak[0],curbForce[j]+curbImpulse[j]/dt);
   h.p=h.p+h.v*dt;
   h.phase+=dt*h.rate;
  }
  p=p+vel*dt;
  a.advance(w,dt);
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
static void pairrun_impl(const double* init,const double* cmd,const double* par,const V* ring,const V* hub,
 const V* normal,const double* bounds,const V* nodes,int faces,int sub,double* out,double* duty,double* roof_out){
 const double outer=1./(1200*sub);Car cars[2];
 for(auto &audit:wheelAudit)for(double &field:audit)field=0.;
 const bool constrained=par[30]<0 || par[32]<0;
 for(int n=0;n<2;n++){
  auto z=init+10*n;cars[n].init(z,{z[6],z[7],z[8]},hub,z[9]);
 }
 for(int step=0;step<4800*sub;step++){
  int i=step/sub,frame=i/10;double* d=out+frame*104;
  // Decide at driver samples, before the force solve. All vehicles and their
  // unsprung masses advance on the same microclock, with the original commands.
  static thread_local int refine=1;
  if(step%sub==0){
   // Stop the subcycling before any roof contact. All 16 uncompressed
   // nodes and both cars must be at least 0.12 m clear. The original
   // load windows continue with the real, independent outer rate.
   double closest=1.e6;
   for(Car &c:cars)for(int k=0;k<16;k++)
    closest=min(closest,c.p.z+c.a(nodes[k]).z);
   refine=closest>.12?128:1;
  }
  in_refinement=refine>1;double dt=outer/refine;
  for(int micro=0;micro<refine;micro++){
  for(int n=0;n<2;n++){
   auto &c=cars[n];
   if(!micro && step%(10*sub)==0){
    c.sample(d+n*10,d+28+n*12,d+52+n*16,hub);
    c.roof_contact.start_frame(c.roof);
    if(!n){d[20]=c.damage;for(int k=0;k<4;k++)d[21+k]=*max_element(c.roof+4*k,c.roof+4*k+4);}
   }
   double delta=cmd[i*4+n*2],drive=cmd[i*4+n*2+1];
   if(n==1 && i>=2220){
    // After the contact zone, slew the steering wheel back toward a clear lane.
    double heading=atan2(c.a.x.y,c.a.x.x);
    double lane=clamp(.043*(2.35-c.p.y)-1.05*heading-.345*c.w.z,-.41,.41);
    delta=clamp(lane,c.steer-1.22*dt,c.steer+1.22*dt);
    drive=abs(c.w.z)>.4?.065:.41;
   }
   c.forces(par,ring,hub,normal,bounds,faces,nodes,dt,delta,drive,n,duty+frame*6+n*3);
  }
  double fn=collision(cars[0],cars[1],par);
  for(int n=0;n<2;n++){
   Car &c=cars[n];c.peak[3]=max(c.peak[3],fn);
   duty[frame*6+3*n+2]+=fn*dt;
   if(constrained)c.constrainedAdvance(dt,par,hub,normal,bounds,faces,n);
   else c.advance(dt,1550-4*par[0]);
   if(micro+1==refine && (step+1)%(10*sub)==0){
    double* l=d+84+10*n;
    for(int j=0;j<6;j++){l[j]=c.peak[j];c.peak[j]=0;}
    l[6]=c.vel.x;l[7]=c.vel.y;l[8]=c.vel.z;l[9]=c.w.norm();
    if(roof_out)for(int j=0;j<RoofContact::sites;j++){
     double* dst=roof_out+((frame*2+n)*RoofContact::sites+j)*RoofContact::fields;
     for(int k=0;k<RoofContact::fields;k++)dst[k]=c.roof_contact.frame[j][k];
    }
   }
  }
  }
  d[25]=d[87];d[26]=d[84];d[27]=d[85];
 }
}

// Optional diagnostics. pairrun's twelve arguments and 104-column stream stay fixed.
extern "C" void pairrun_wheel_audit(double* audit){
 for(int wheel=0;wheel<8;wheel++)for(int field=0;field<auditFields;field++)
  audit[wheel*auditFields+field]=wheelAudit[wheel][field];
}

extern "C" void pairrun(const double* init,const double* cmd,const double* par,const V* ring,const V* hub,
 const V* normal,const double* bounds,const V* nodes,int faces,int sub,double* out,double* duty){
 pairrun_impl(init,cmd,par,ring,hub,normal,bounds,nodes,faces,sub,out,duty,nullptr);
}

extern "C" void pairrun_roof(const double* init,const double* cmd,const double* par,const V* ring,const V* hub,
 const V* normal,const double* bounds,const V* nodes,int faces,int sub,double* out,double* duty,double* roof_out){
 pairrun_impl(init,cmd,par,ring,hub,normal,bounds,nodes,faces,sub,out,duty,roof_out);
}
