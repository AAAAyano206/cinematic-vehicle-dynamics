"""Patch the final contact/traction.py top kernel with history-dependent roof links."""


def transform(s: str) -> str:
    """Change the roof block only, preserving the Top contact law and ABI."""
    start = 'struct RoofContact {'
    end = '\n};\n\nthread_local bool in_refinement=false;'
    if s.count(start) != 1 or s.count(end) != 1:
        raise ValueError('expected one RoofContact block in the Top kernel')
    left = s.index(start)
    right = s.index(end, left)
    roof = s[left:right]
    if (roof.count('apply_net(arm+Z*clamp(penetration,0.,.032),force);') != 1
            or roof.count('solve_site(contact[i]*roof_ratio,') != 1
            or roof.count('pose(patch[i]-Z*total)') != 1
            or 'dissipated_roof_work' in roof):
        raise ValueError('expected the unmodified final traction Top roof block')

    changes = (
        (
            ' double previous_total[sites]={};',
            ''' double previous_total[sites]={};
 // Cumulative plastic work in joules, owned by this vehicle for the entire run.
 double dissipated_roof_work[sites]={};''',
        ),
        (
            '    edge[i][d]=contact_k*(d<2 ? (rail?1.20:.65) : (header?.95:.45));',
            '''    // Both directions of a link see the same committed work from prior substeps.
    const double work=max(dissipated_roof_work[i],dissipated_roof_work[peer[i][d]]);
    const double remaining=1.-.35*work/(work+600.);
    edge[i][d]=contact_k*(d<2 ? (rail?1.20:.65) : (header?.95:.45))*remaining;''',
        ),
        (
            '   record(i,force,column,beam,damper,residual,penetration,plastic_work);',
            '''   record(i,force,column,beam,damper,residual,penetration,plastic_work);
   // Only positive contact can damage links. Elastic unloading uses the same
   // weakened links and the original implicit dashpot; unloading cannot heal.
   if(normal>0.)dissipated_roof_work[i]+=plastic_work;''',
        ),
    )
    for original, replacement in changes:
        if roof.count(original) != 1:
            raise ValueError(f'unexpected Top roof source near {original.strip()}')
        roof = roof.replace(original, replacement, 1)
    return s[:left] + roof + s[right:]
