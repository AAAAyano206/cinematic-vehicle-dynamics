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
  double old_p[sites],old_q[sites],q[sites],gap[sites];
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
  const double projected_k=projection*projection*contact_k;
  for(int sweep=0;sweep<24;sweep++){
   double largest=0.;
   for(int i=0;i<sites;i++){
    double rhs=damp[i]/dt*old_q[i];
    for(int d=0;d<4;d++)rhs+=edge[i][d]*q[peer[i][d]];
    double u=rhs/diag[i],new_p=old_p[i];
    if(projection>0 && gap[i]>projection*u){
     const double drive=projection*contact_k*gap[i];
     u=(rhs+drive)/(diag[i]+projected_k);
     // The compression column yields against an independent hardening state.
     // Each iterate uses the substep's old permanent set, not the last iterate.
     if(col[i]*u>y0[i]+hard*old_p[i] && old_p[i]<cap){
      u=(rhs+drive+projected_k*(old_p[i]+y0[i]/hard))/
        (diag[i]+projected_k*(1.+col[i]/hard));
      new_p=(col[i]*u-y0[i])/hard;
      if(new_p>cap){
       new_p=cap;
       u=(rhs+projection*contact_k*(gap[i]-projection*(cap-old_p[i])))/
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
   const double normal=contact_k*max(0.,penetration);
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
