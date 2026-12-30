"""Progressive joint failure with a history-dependent, irreversible opening law."""
def transform(text):
    old='const double remaining=1.-.35*work/(work+600.);'
    assert text.count(old)==1
    # Parameters are a sensitivity test, not a measured weld-energy calibration.
    return text.replace(old,'''const double u=clamp((work-350.)/150.,0.,1.);
    const double remaining=(1.-.35*work/(work+600.))*(1.-u*u*(3.-2.*u));''')
