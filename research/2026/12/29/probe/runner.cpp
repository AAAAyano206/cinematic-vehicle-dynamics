// Fixed interpreter for generated scalar expression DAGs. No generated source is executed.
#include <algorithm>
#include <cmath>
extern "C" int integrate(int count, const double *x, const double *code,
                         const int *sizes, double *q, double *v, double *force, int *counts){
 constexpr int T=1536;
 constexpr double dt=1./4800;
 int invalid=0;
 for(int i=0;i<count;i++){
  double pos=0,vel=10*x[3*i+2],peak=0,J=0,previous=0;
  bool clipped=false; double memory[4][3]={};
  int n=i*(T+1);
  q[n]=pos; v[n]=vel;
  for(int k=0;k<T;k++){
   int stage=pos>0?(vel>0?0:1):(vel<0?2:3);
   counts[4*i+stage]++;
   double buf[512]={1.,pos/.1,vel*.1,x[3*i]-1,x[3*i+1]-1,x[3*i+2],k/double(T),peak/.1,J/100.,previous/10000.,memory[stage][0],memory[stage][1],memory[stage][2]};
   double acc=0,f=0;
   for(int j=0;j<sizes[stage];j++){
    const double *r=code+6*(stage*500+j);
    double a=buf[int(r[1])],b=buf[int(r[2])],w;
    switch(int(r[0])){
     case 0:w=a;break;
     case 1:w=a*b;break;
     case 2:w=std::abs(a);break;
     case 3:w=std::sqrt(std::abs(a));break;
     case 4:w=std::max(0.,a-r[3]);break;
     case 5:w=std::sin(a*r[3]);break;
     case 6:w=std::cos(a*r[3]);break;
     case 7:w=std::max(0.,r[3]-a);break;
     case 8:w=a>r[3]?1.:0.;break;
     case 9:w=a<r[3]?1.:0.;break;
     default:return -1;
    }
    w=std::clamp(w,-1.e5,1.e5);
    buf[13+j]=w;
    acc+=w*r[4];f+=w*r[5];
   }
   if(!std::isfinite(acc+f))return -1;
   f=pos>0?std::max(0.,f):0;
   acc+=code[6*(stage*500+499)+3]*f;
   if(std::abs(acc)>1e5 || f>1e6)clipped=true;
   acc=std::clamp(acc,-1e5,1e5);f=std::min(f,1e6);
   // Update AFTER inference. Every branch tracks history even while inactive.
   for(int h=0;h<4;h++){
    const double signals[]={pos/.1,vel*.1,std::max(0.,pos/.1),std::max(0.,-pos/.1),
      std::abs(vel*.1),f/10000.,double(pos>0),std::max(0.,vel*.1),std::max(0.,-vel*.1),
      memory[h][0],memory[h][1],memory[h][2]};
    for(int j=0;j<3;j++){
     const double *m=code+6*(h*500+496+j);
     if(m[1]==0)break;
     const double gate[]={1.,double(pos>0),double(pos<=0),double(vel<=0)};
     double signal=(signals[int(m[0])]+m[3]*signals[0]+m[4]*signals[1]+m[5]*signals[5])*gate[int(m[2])];
     memory[h][j]+=m[1]*(signal-memory[h][j]);
    }
   }
   previous=f;J+=dt*f;
   vel+=dt*acc;pos+=dt*vel;
   peak=std::max(peak,pos);
   q[n+k+1]=pos;v[n+k+1]=vel;force[i*T+k]=f;
  }
  invalid+=clipped;
 }
 return invalid;
}
