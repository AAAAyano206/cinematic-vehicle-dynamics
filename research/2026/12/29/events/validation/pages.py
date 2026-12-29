"""Build separate standalone review pages from the same renderer and local evidence."""
from pathlib import Path
import viewer

root=Path(__file__).resolve().parents[1]
produce=viewer.payload
for branch,names,title in [('extension',('gamma','delta'),'松弛与阀门'),('latent',('omega','sigma'),'热耗散与不可逆压密')]:
    viewer.RESULTS=root/branch/'results'
    def payload():
        result=produce()
        for j,group in enumerate(result['groups']):group['system']=names[j%2]
        return result
    viewer.payload=payload
    template=viewer.HTML
    viewer.HTML=template.replace('大场面复刻研究 / 事件盲测','接触事件盲测 / '+title)
    viewer.main()
    viewer.HTML=template
