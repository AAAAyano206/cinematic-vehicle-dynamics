"""Pure source transformation of the final Contact Top C++ kernel."""

_TOP = "apply_net(arm+Z*clamp(penetration,0.,.032),force);"
_ANCHOR = "// A2_ROOF_NETWORK_V1."
_MARKER = "// FUSION_TREAD_PRESSURE_V1"

_PATCH = r"""
// FUSION_TREAD_PRESSURE_V1
// Three circumferential by five axial quadrature sites on the live tire ring.
// Pressure is non-negative and normalized to the wheel's existing normal load.
struct RoadPatch {
 V arm[15], center;
 double share[15]={};
 int count=0;
};

RoadPatch roadPatch(const R& pose,const V* ring,V wheel,V lowest){
 RoadPatch patch;
 const double depth=max(0.,-wheel.z-lowest.z);
 const double down=hypot(pose.x.z,pose.z.z);
 const double midpoint=atan2(-pose.z.z,-pose.x.z)*(96./(2.*M_PI));
 const double radius=hypot(ring[2].x,ring[2].z);
 const double half=acos(clamp(1.-depth/max(1e-9,radius*down),0.,1.));
 const double spread=.75*half*(96./(2.*M_PI));
 constexpr double axial[]={1.,4.,2.,4.,1.};
 double total=0.;
 for(int sector=-1;sector<=1;sector++){
  const double index=midpoint+sector*spread;
  const int whole=int(floor(index)), lo=(whole%96+96)%96, hi=(lo+1)%96;
  const double alpha=index-whole, angular=sector==0?4.:1.;
  for(int j=0;j<5;j++){
   const V local=ring[5*lo+j]*(1.-alpha)+ring[5*hi+j]*alpha;
   const V arm=pose(local);
   const double compression=max(0.,-wheel.z-arm.z);
   if(compression==0.)continue;
   const int k=patch.count++;
   // At the deformed interface compute both slip and the applied wrench.
   patch.arm[k]=arm+Z*compression;
   patch.share[k]=angular*axial[j]*compression*sqrt(compression);
   total+=patch.share[k];
  }
 }
 if(total<=1e-18){
  patch.count=1;
  patch.arm[0]=lowest+Z*depth;
  patch.share[0]=1.;
  patch.center=patch.arm[0];
  return patch;
 }
 for(int k=0;k<patch.count;k++){
  patch.share[k]/=total;
  patch.center=patch.center+patch.arm[k]*patch.share[k];
 }
 return patch;
}

"""

_OLD_TIRE = """   V tirevel=h.v+w.cross(low),forward=V{a.x.x,a.x.y,0}.unit(),side=Z.cross(forward);"""
_NEW_TIRE = """   const RoadPatch contact=load>0?roadPatch(a,ring,h.p,low):RoadPatch{};
   V tirevel=h.v+w.cross(load>0?contact.center:low);
   V forward=V{a.x.x,a.x.y,0}.unit(),side=Z.cross(forward);"""

_OLD_FRICTION = """   double lat=across.dot(tirevel);
   double corner=(j<2?52000.:56000.)/max(4.,abs(speed));
   double C=other && par[24]>0?(j<2?par[24]:par[25]):(j<2?par[20]:par[21]); double grip=par[26+other]; double demand=-(C*corner*upright+3000*(1-upright))*lat;
   double Fy=load>0?grip*load*tanh(demand/(grip*load)):0;"""
_NEW_FRICTION = """   const double corner=(j<2?52000.:56000.)/max(4.,abs(speed));
   const double C=other && par[24]>0?(j<2?par[24]:par[25]):(j<2?par[20]:par[21]);
   const double grip=max(0.,par[26+other]);
   const double lateral_stiffness=C*corner*upright+3000*(1-upright);"""

_OLD_WRENCH = """   V road=Z*load+along*(drive-(.010+.55*(1-upright))*load*clamp(speed,-1.,1.))+across*Fy;
   fw=fw+road; T=T+low.cross(road);"""
_NEW_WRENCH = """   for(int k=0;k<contact.count;k++){
    const V arm=contact.arm[k], slip=h.v+w.cross(arm);
    const double weight=contact.share[k], normal=load*weight;
    const double capacity=grip*normal;
    const double lat=across.dot(slip), speed_at_site=along.dot(slip);
    double longitudinal=drive*weight-(.010+.55*(1-upright))*normal*clamp(speed_at_site,-1.,1.);
    double lateral=capacity>0?capacity*tanh(-weight*lateral_stiffness*lat/capacity):0.;
    const double demand=hypot(longitudinal,lateral);
    if(demand>capacity){
     const double ratio=capacity/demand;
     longitudinal*=ratio;lateral*=ratio;
    }
    const V force=Z*normal+along*longitudinal+across*lateral;
    fw=fw+force;
    T=T+arm.cross(force);
   }"""


def transform(s: str) -> str:
    """Add tire contact-patch forces to Top source without touching its ABI."""
    if s.count(_TOP) != 1:
        raise ValueError("expected the final Contact Top kernel")
    if _MARKER in s:
        if s.count(_MARKER) == 1 and all(
            s.count(chunk) == 1 for chunk in (_NEW_TIRE, _NEW_FRICTION, _NEW_WRENCH)
        ):
            return s
        raise ValueError("found an incomplete or duplicate Fusion patch")
    edits = (
        (_ANCHOR, _PATCH + _ANCHOR),
        (_OLD_TIRE, _NEW_TIRE),
        (_OLD_FRICTION, _NEW_FRICTION),
        (_OLD_WRENCH, _NEW_WRENCH),
    )
    for old, new in edits:
        if s.count(old) != 1:
            raise ValueError(f"missing or ambiguous source anchor: {old.splitlines()[0]}")
        s = s.replace(old, new, 1)
    return s
