from report import *
r=read(ROOTDIR/'results/second.json')
assert r['lock']==sha(ROOTDIR/'results/strata.json')
summarize(r['rows'])
extra(r)
