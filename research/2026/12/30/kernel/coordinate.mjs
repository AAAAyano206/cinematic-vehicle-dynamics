export async function coordinate(evidence, send, receipts) {
  const {round, source, paired, development} = evidence;
  if (!/^[a-z]+$/.test(round) || !/^[a-f0-9]{64}$/.test(source)) throw Error("invalid source");
  if (!Array.isArray(paired) || paired.length !== 3 || paired.some(v => !Number.isInteger(v) || v<0)) throw Error("missing pairs");
  if (typeof development !== 'object' || development === null) throw Error("missing development record");
  const phase = paired.slice(1).every(n=>n===0) ? 'replace' : 'challenge';
  const brief = JSON.stringify({round,source,development});
  // Never forward the fixed judge's labels or held-out data to an author.
  const duties = {
    1: "独立验证开发轨迹预算及各对照实际消耗，写 review/"+round+"-budget.md。",
    2: phase==='replace' ? "请阅读论文并提出不同数学机制，写 review/"+round+"-research.md。" :
      "根据反例查论文并独立实现下一代物理候选生成方法。只写 transform.py、review/transform.md。遵循 grow.py 的 propose(parent,x,reference,budget=6) 物理接口，复用已有审核函数。不要修改其他文件，不读任何固定回归、测量留出或盲题。直接完成可测试的版本，完成即冻结。",
    3: "仅从开发侧量化候选排序与真实录用之间的误差，写 review/"+round+"-ranking.md。",
    4: "审视最简方程生成方法，给出实际可比较的消融，写 review/"+round+"-minimal.md。",
    5: "独立审核配对归因，结果写 review/"+round+"-judge.md，不开盲题。",
    6: "检查各版本谱系和拒绝记录，写 review/"+round+"-audit.md。"
  };
  for (const id of Object.keys(duties)) {
    const key = source + '/' + id;
    if (receipts[key]) continue;
    receipts[key] = {status:'reserved',phase};
    await send(Number(id), duties[id]+" 开发反馈 "+brief,key);
    receipts[key].status='submitted';
  }
  return receipts;
}
