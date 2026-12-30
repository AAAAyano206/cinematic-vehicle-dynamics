"""Derive the contact-only revision from the archived Cushion kernel."""
from pathlib import Path

BASE = Path(__file__).resolve().parents[2] / "2026-12-29-coupled"


def source():
    code = (BASE / "code/layer128.cpp").read_text()

    def replace(old, new):
        nonlocal code
        if code.count(old) != 1:
            raise ValueError("Cushion source does not uniquely match the contact patch")
        code = code.replace(old, new)

    replace("struct Wheel{V p,v;double phase,rate;};", """struct Wheel{V p,v;double phase,rate;};
// Limits are metres of allowed raw envelope compression. Set zero to disable.
thread_local double tread_road=0.,tread_curb=0.,roof_knee=0.,roof_ratio=1.,tread_penalty=0.;
extern "C" void contact_limits(double road,double curb,double knee,double ratio,double penalty){
 tread_road=road;tread_curb=curb;roof_knee=knee;roof_ratio=ratio;tread_penalty=penalty;
}""")
    start = "    const double projected_k=projection*projection*contact[i];"
    end = "    largest=max(largest,abs(u-q[i]));"
    i, j = code.index(start), code.index(end)
    replace(code[i:j], """    double rhs=damp[i]/dt*old_q[i];
    for(int d=0;d<4;d++)rhs+=edge[i][d]*q[peer[i][d]];
    double u=0.,new_p=old_p[i];
    auto solve_site = [&](double k,double active_gap){
     u=rhs/diag[i];new_p=old_p[i];
     const double projected_k=projection*projection*k;
     if(projection<=0 || active_gap<=projection*u)return;
     const double drive=projection*k*active_gap;
     u=(rhs+drive)/(diag[i]+projected_k);
     if(col[i]*u>y0[i]+hard*old_p[i] && old_p[i]<cap){
      u=(rhs+drive+projected_k*(old_p[i]+y0[i]/hard))/
        (diag[i]+projected_k*(1.+col[i]/hard));
      new_p=(col[i]*u-y0[i])/hard;
      if(new_p>cap){
       new_p=cap;
       u=(rhs+projection*k*(active_gap-projection*(cap-old_p[i])))/
         (diag[i]+projected_k);
      }
      new_p=clamp(new_p,old_p[i],cap);
     }
    };
    solve_site(contact[i],gap[i]);
    if(roof_ratio>1. && gap[i]-projection*(u+new_p-old_p[i])>roof_knee)
     solve_site(contact[i]*roof_ratio,gap[i]-(1.-1./roof_ratio)*roof_knee);
""")
    replace("   const double normal=contact[i]*max(0.,penetration);", """   const double normal=contact[i]*(max(0.,penetration)
       +(roof_ratio-1.)*max(0.,penetration-roof_knee));""")
    replace("WheelConstraint rows[28]", "WheelConstraint rows[36]")
    replace("   double load=drag(-h.p.z-low.z,h.v.z+w.cross(low).z,285000,3400);",
            """   double load=drag(-h.p.z-low.z,h.v.z+w.cross(low).z,285000,3400);
   if(tread_penalty>0. && tread_road>0.)
    load+=tread_penalty*285000.*max(0.,-h.p.z-low.z-tread_road);""")
    replace("     double force=drag(-gap,(h.v+w.cross(pt)).dot(n),trip,par[7]);",
            """     double force=drag(-gap,(h.v+w.cross(pt)).dot(n),trip,par[7]);
     if(tread_penalty>0. && tread_curb>0.)
      force+=tread_penalty*trip*max(0.,-gap-tread_curb);""")
    replace("const V* normal,const double* bounds,int faces,int car){",
            "const V* normal,const double* bounds,int faces,int car,const V* ring){")
    replace("    add(j,Z,(h.p+road).z-.00015,road,false,1,true);", """    add(j,Z,(h.p+road).z-.00015,road,false,1,true);
    if(tread_road>0. && tread_penalty==0.){
     const V tread=bottom(a,Z,ring);
     const double clearance=(h.p+tread).z+tread_road;
     if(clearance<.02)add(j,Z,clearance,tread,false,1,true);
    }""")
    replace("     add(j,n,gap-.00015,pt,false,2,true);", """     add(j,n,gap-.00015,pt,false,2,true);
     if(tread_curb>0. && tread_penalty==0.){
      double clearance=-1.e10;V face,tread;
      for(int k=0;k<faces;k++){
       const V candidate=bottom(a,normal[k],ring);
       const double g=(h.p+candidate).dot(normal[k])-bounds[k];
       if(g>clearance){clearance=g;face=normal[k];tread=candidate;}
      }
      clearance+=tread_curb;
      if(clearance<.02)add(j,face,clearance,tread,false,2,true);
     }""")
    replace("c.constrainedAdvance(dt,par,hub,normal,bounds,faces,n)",
            "c.constrainedAdvance(dt,par,hub,normal,bounds,faces,n,ring)")
    return code
