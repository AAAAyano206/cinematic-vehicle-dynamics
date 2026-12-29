"""Build results/viewer.html from the four released trace bundles and scores (requires NumPy)."""

from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


RESULTS = Path(__file__).resolve().parents[1] / "results"
HZ = 4800
STEPS = 1536
ARMS = ("truth", "second", "third", "cut")
CHANNELS = ("q", "v", "f")


def events(q, v, f):
    """Mirror the released judge's boundary and second-contact conventions."""
    index = np.arange(len(q))
    positive = q > 0

    def first(mask):
        matches = np.flatnonzero(mask)
        return int(matches[0]) if matches.size else len(q)

    pressed = first(positive)
    separation = first(~positive & (index > pressed))
    slowdown = np.r_[False, (v[:-1] > 0) & (v[1:] <= 0)]
    unload = first(slowdown & (index > pressed) & (index < separation))
    recontact = first(positive & (index > separation))
    end = first(~positive & (index > recontact))
    rebound = -float(v[separation]) if separation < len(q) else None
    return {
        "unload": unload if unload < len(q) else None,
        "separation": separation if separation < len(q) else None,
        "recontact": recontact if recontact < len(q) else None,
        "end": end if end < len(q) else None,
        "peak": max(0.0, float(q.max())) * 1000,
        "rebound": rebound if rebound is not None and rebound >= 0 else None,
        "impulse": float(f[recontact:end].sum()) / HZ if recontact < len(f) else None,
        "censored": recontact < len(q) and end == len(q),
    }


def payload():
    scores = json.loads((RESULTS / "scores.json").read_text(encoding="utf-8"))
    groups = []
    for group_index in range(4):
        with np.load(RESULTS / f"case-{group_index}.npz", allow_pickle=False) as bundle:
            indices = bundle["indices"]
            query = bundle["query"]
            if query.shape != (len(indices), 3) or not np.isfinite(query).all():
                raise ValueError(f"Invalid query coordinates for case {group_index}")
            traces = {}
            for arm in ARMS:
                channels = tuple(bundle[f"{arm}_{channel}"] for channel in CHANNELS)
                for channel, values, length in zip(CHANNELS, channels, (STEPS + 1, STEPS + 1, STEPS)):
                    if values.shape != (len(indices), length) or not np.isfinite(values).all():
                        raise ValueError(f"Invalid trace shape or values: case {group_index}, {arm}_{channel}")
                traces[arm] = channels
            samples = []
            for row, index in enumerate(indices):
                points = {arm: tuple(channel[row] for channel in traces[arm]) for arm in ARMS}
                readouts = {arm: events(*points[arm]) for arm in ARMS}
                packed = np.concatenate([channel for arm in ARMS for channel in points[arm]])
                samples.append({
                    "index": int(index),
                    "query": query[row].tolist(),
                    "events": readouts,
                    "trace": b64encode(packed.astype("<f8", copy=False).tobytes()).decode("ascii"),
                })
        groups.append({
            "system": ("alpha", "beta")[group_index % 2],
            "batch": group_index // 2 + 1,
            "samples": samples,
            "scores": {
                arm: [
                    {
                        "peak": scores["tables"][arm]["stats"][group_index][condition][0][0],
                        "event": scores["tables"][arm]["stats"][group_index][condition][1][0],
                        "miss": scores["tables"][arm]["fn"][group_index][condition][4],
                        "falseAlarm": scores["tables"][arm]["fp"][group_index][condition][4],
                    }
                    for condition in (0, 2)
                ]
                for arm in ARMS if arm != "truth"
            },
        })
    return {
        "hz": HZ,
        "steps": STEPS,
        "groups": groups,
        "strict": {arm: scores["summary"][arm]["strict"] for arm in ("second", "third")},
        "cells": sum(len(group) for group in scores["truth_counts"]),
    }


HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'sha256-__SCRIPT_HASH__'; style-src 'sha256-__STYLE_HASH__'; base-uri 'none'; form-action 'none'">
<title>接触事件审查｜大场面复刻研究</title>
<style>__STYLE__</style>
</head>
<body>
<header class="hero">
  <div class="wrap intro">
    <div>
      <p class="eyebrow">大场面复刻研究 / 事件盲测</p>
      <h1>接触事件审查</h1>
      <p class="lede">从压入到分离，再到第二次接触。逐帧比较仿真参考、第二代、第三代和切断项继承对照。</p>
    </div>
    <div class="outcome">
      <span>相对亲代严格通过</span>
      <div><span>第二代 <strong id="strict-second"></strong></span><span>第三代 <strong id="strict-third"></strong></span></div>
      <small>覆盖两批、两系统、两种材料与两种评分频率</small>
    </div>
  </div>
</header>
<main class="wrap">
  <section class="panel controls" aria-label="选择轨迹和比较方法">
    <div class="selectors">
      <label for="system">系统<select id="system"></select></label>
      <label for="batch">批次<select id="batch"></select></label>
      <label for="sample">审查样本<select id="sample"></select></label>
    </div>
    <div class="sample-context"><span id="coverage"></span><span id="query"></span></div>
    <fieldset id="arms"><legend>显示曲线</legend></fieldset>
  </section>

  <section class="panel timeline" aria-labelledby="timeline-title">
    <div class="section-head">
      <div><h2 id="timeline-title">再接触时间轴</h2><p>粗线标记第二段接触，空心端点表示窗口结束时仍在接触。</p></div>
      <div class="actions">
        <button type="button" id="focus">聚焦再接触</button>
        <button type="button" id="reset">全时段</button>
      </div>
    </div>
    <div id="tracks" class="tracks"></div>
    <div class="timeline-axis"><span id="time-start"></span><span>时间（ms）</span><span id="time-end"></span></div>
    <div class="slider">
      <label for="cursor">读数游标</label>
      <input type="range" id="cursor" min="0" step="1">
      <output id="time" for="cursor"></output>
    </div>
    <p class="hint">点击曲线或时间轴定位。也可聚焦游标后用方向键逐步查看。</p>
    <div class="table-scroll" tabindex="0" aria-label="游标数值">
      <table><thead><tr><th scope="col">方法</th><th scope="col">位移（mm）</th><th scope="col">速度（m/s）</th><th scope="col">接触力（kN）</th></tr></thead><tbody id="readout"></tbody></table>
    </div>
  </section>

  <section class="charts" aria-label="三通道轨迹">
    <article class="panel chart"><h2>有符号位移 <small>mm</small></h2><p>正值对应压入，零线标记接触边界。</p><canvas id="chart-q" role="img" aria-label="有符号位移随时间变化图"></canvas></article>
    <article class="panel chart"><h2>有符号速度 <small>m/s</small></h2><p>正值朝向接触面，负值离开接触面。</p><canvas id="chart-v" role="img" aria-label="有符号速度随时间变化图"></canvas></article>
    <article class="panel chart force"><h2>正面接触力 <small>kN</small></h2><p>显示各步起点读数。末边界只有位移和速度。</p><canvas id="chart-f" role="img" aria-label="正面接触力随时间变化图"></canvas></article>
  </section>

  <section class="panel detail" aria-labelledby="events-title">
    <div class="section-head"><div><h2 id="events-title">当前样本的事件读数</h2><p>时刻取首个符合判据的步边界。冲量积分到第二段接触结束或观测窗末。</p></div></div>
    <div class="table-scroll" tabindex="0" aria-label="当前样本事件表">
      <table class="wide"><thead><tr><th scope="col">方法</th><th scope="col">卸载（ms）</th><th scope="col">分离（ms）</th><th scope="col">回弹（m/s）</th><th scope="col">再接触（ms）</th><th scope="col">再接触冲量（N·s）</th></tr></thead><tbody id="events"></tbody></table>
    </div>
  </section>
  <section class="panel detail" aria-labelledby="scores-title">
    <div class="section-head"><div><h2 id="scores-title">当前条件的盲测评分</h2><p id="score-context"></p></div></div>
    <div class="table-scroll" tabindex="0" aria-label="当前条件评分表">
      <table class="wide scores"><thead><tr><th scope="col">方法</th><th scope="col">峰值平均绝对误差（mm）</th><th scope="col">综合事件损失</th><th scope="col">再接触漏报</th><th scope="col">再接触误报</th></tr></thead><tbody id="scores"></tbody></table>
    </div>
  </section>
  <footer>数据来自 case-0.npz 至 case-3.npz 和 scores.json。再接触指首次分离后再次进入正侵入区间。“未观察”仅对应当前 320 ms 窗口。</footer>
</main>
<script id="audit-data" type="application/json">__DATA__</script>
<script>__SCRIPT__</script>
</body>
</html>
"""

STYLE = """
:root {
  color-scheme: light;
  font-family: "PingFang SC", "Microsoft YaHei", system-ui, sans-serif;
  color: #12253b;
  background: #edf2f6;
  --ink: #12253b;
  --muted: #465c70;
  --line: #dce5ed;
  --teal: #08676c;
  font-synthesis: none;
}
* { box-sizing: border-box; }
body { margin: 0; font-size: 15px; line-height: 1.55; }
.wrap { width: min(1344px, calc(100% - 80px)); margin-inline: auto; }
.hero { color: #f6fbff; background: linear-gradient(115deg, #10253c, #133d50); }
.intro { display: grid; grid-template-columns: minmax(0, 1fr) minmax(310px, 360px); gap: 40px; align-items: end; padding-block: 46px 40px; }
.eyebrow { color: #a1e5df; font-weight: 650; font-size: 13px; letter-spacing: .08em; margin: 0 0 8px; }
h1, h2, p { margin: 0; }
h1 { font-size: clamp(34px, 5vw, 58px); font-weight: 720; line-height: 1.12; letter-spacing: -.035em; }
.lede { color: #d0e1ec; max-width: 640px; margin-top: 16px; }
.outcome { border: 1px solid #71909f; border-radius: 14px; padding: 15px 18px; color: #d9e9f1; font-size: 13px; }
.outcome div { display: flex; gap: 22px; margin-block: 5px; }
.outcome strong { font-size: 23px; color: #fff; font-variant-numeric: tabular-nums; margin-inline-start: 4px; }
.outcome small { font-size: 12px; }
main { padding-block: 24px 34px; display: grid; gap: 15px; }
.panel { min-width: 0; background: #fff; border: 1px solid var(--line); border-radius: 14px; padding: 19px 22px; }
.controls { display: grid; gap: 13px; }
.selectors { display: grid; grid-template-columns: 1fr 1fr 2fr; gap: 12px; }
.selectors label { min-width: 0; color: var(--muted); font-size: 13px; font-weight: 650; }
select, button { font: inherit; min-height: 42px; color: var(--ink); border: 1px solid #aabcca; border-radius: 8px; background-color: #fff; }
select { display: block; margin-top: 5px; width: 100%; padding-inline: 8px; }
button { padding-inline: 13px; cursor: pointer; font-weight: 650; font-size: 13px; }
button:hover:enabled { background: #e8f5f4; }
button:disabled { color: #607485; background: #f1f4f7; cursor: default; }
:focus-visible { outline: 3px solid #137f86; outline-offset: 3px; }
.sample-context { display: flex; gap: 4px 20px; flex-wrap: wrap; color: var(--muted); font-size: 13px; }
#arms { display: flex; flex-wrap: wrap; gap: 7px 19px; margin: 0; padding: 0; border: 0; min-width: 0; }
#arms legend { margin-bottom: 4px; font-size: 13px; font-weight: 650; color: var(--muted); padding: 0; }
#arms label { min-height: 36px; display: flex; align-items: center; gap: 6px; cursor: pointer; white-space: nowrap; }
input[type=checkbox], input[type=range] { accent-color: var(--teal); }
input[type=checkbox] { width: 16px; height: 16px; margin: 0; }
.swatch { display: inline-block; width: 22px; border-top: 3px solid; flex: 0 0 22px; vertical-align: middle; margin-right: 3px; }
.truth { --series: #142d47; }
.second { --series: #086d72; }
.third { --series: #7042a6; }
.cut { --series: #aa480f; }
.swatch { border-color: var(--series); }
.swatch.second, .swatch.cut { border-top-style: dashed; }
.swatch.third { border-top-style: dotted; }
.section-head { display: flex; align-items: flex-start; justify-content: space-between; flex-wrap: wrap; gap: 10px 15px; margin-bottom: 13px; }
h2 { font-size: 20px; line-height: 1.3; }
.section-head p, .chart p, .hint, footer { color: var(--muted); font-size: 13px; margin-top: 4px; }
.actions { display: flex; flex-wrap: wrap; gap: 7px; }
.tracks { display: grid; gap: 4px; }
.track { display: grid; grid-template-columns: 93px minmax(0, 1fr); align-items: center; gap: 9px; font-size: 13px; font-weight: 650; }
.track canvas { width: 100%; height: 29px; display: block; cursor: crosshair; border-radius: 5px; }
.timeline-axis { display: flex; justify-content: space-between; margin-left: 102px; margin-top: 3px; color: var(--muted); font-size: 12px; }
.slider { display: grid; grid-template-columns: 93px minmax(0, 1fr) 98px; align-items: center; gap: 9px; font-size: 13px; font-weight: 650; margin-top: 5px; }
.slider input { width: 100%; margin: 0; min-height: 36px; cursor: ew-resize; }
.slider output { text-align: right; font-variant-numeric: tabular-nums; color: var(--teal); }
.hint { margin: 1px 0 9px; }
.charts { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 15px; }
.chart { padding-bottom: 14px; }
.chart h2 small { color: var(--muted); font-size: 13px; font-weight: 600; margin-inline-start: 5px; }
.chart canvas { width: 100%; height: 248px; display: block; cursor: crosshair; margin-top: 8px; }
.force { grid-column: 1 / -1; }
.table-scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; font-size: 13px; }
.wide { min-width: 660px; }
.scores { min-width: 580px; }
th, td { padding: 8px 9px; text-align: right; border-bottom: 1px solid var(--line); white-space: nowrap; }
th:first-child, td:first-child { text-align: left; padding-left: 5px; }
thead th { color: var(--muted); background: #f3f7f9; font-weight: 650; }
tbody th { font-weight: 650; }
tbody tr:last-child > * { border-bottom: 0; }
td.flag { color: #853707; font-weight: 650; }
footer { margin: 0; padding-inline: 2px; }
@media (max-width: 820px) {
  .wrap { width: calc(100% - 32px); }
  .intro { grid-template-columns: 1fr; gap: 20px; padding-block: 29px 24px; }
  .outcome { max-width: 460px; }
  .charts { grid-template-columns: minmax(0, 1fr); }
  .chart canvas { height: 228px; }
}
@media (max-width: 500px) {
  .wrap { width: calc(100% - 24px); }
  main { padding-top: 13px; gap: 11px; }
  .panel { padding: 13px; border-radius: 11px; }
  .selectors { grid-template-columns: 1fr 1fr; gap: 8px; }
  .selectors label:last-child { grid-column: 1 / -1; }
  .charts { gap: 11px; }
  .track, .slider { grid-template-columns: 66px minmax(0, 1fr); gap: 6px; }
  .slider { grid-template-columns: 66px minmax(0, 1fr) 70px; }
  .timeline-axis { margin-left: 72px; }
  th, td { padding-inline: 4px; }
}
"""

SCRIPT = """
"use strict";
const byId = id => document.getElementById(id);
const data = JSON.parse(byId("audit-data").textContent);
const arms = [
  { id: "truth", label: "仿真参考", short: "仿真参考", color: "#142d47", dash: [] },
  { id: "second", label: "第二代", short: "第二代", color: "#086d72", dash: [9, 4] },
  { id: "third", label: "第三代", short: "第三代", color: "#7042a6", dash: [2, 4] },
  { id: "cut", label: "切断项继承（cut）", short: "cut", color: "#aa480f", dash: [12, 4, 3, 4] },
];
const channels = {
  q: { scale: 1000, size: data.steps + 1 },
  v: { scale: 1, size: data.steps + 1 },
  f: { scale: 0.001, size: data.steps },
};
const systems = [...new Set(data.groups.map(group => group.system))];
const batches = [...new Set(data.groups.map(group => group.batch))];
const systemSelect = byId("system");
const batchSelect = byId("batch");
const sampleSelect = byId("sample");
const cursor = byId("cursor");
const cache = new WeakMap();
const armInputs = new Map();
const readoutCells = new Map();
const charts = Object.keys(channels).map(id => ({ id, canvas: byId("chart-" + id) }));
const timeMs = step => step * 1000 / data.hz;
const decimal = (value, places = 2) => value.toFixed(places).replace(/^-0(?=\\.0+$)/, "0");
const eventMs = step => step === null ? "未观察" : decimal(timeMs(step));
const lastStep = data.steps;
const state = { group: null, sample: null, traces: null, step: 0, low: 0, high: lastStep };
let pendingPaint = 0;

function make(tag, content, className) {
  const node = document.createElement(tag);
  if (content !== undefined) node.textContent = content;
  if (className) node.className = className;
  return node;
}

function setOptions(select, items) {
  select.replaceChildren(...items.map(([value, label]) => new Option(label, value)));
}

function material(index) {
  return index < 64 ? "基础工况" : "材料外推";
}

function eventDisagreement(sample, id) {
  const expected = sample.events.truth.recontact;
  const actual = sample.events[id].recontact;
  if (expected !== null && actual === null) return "漏报";
  if (expected === null && actual !== null) return "误报";
  return "";
}

function sampleLabel(sample) {
  const mismatch = eventDisagreement(sample, "second");
  const expected = sample.events.truth.recontact;
  const actual = sample.events.second.recontact;
  let note = mismatch ? "二代" + mismatch : "参考未再接触";
  if (!mismatch && expected !== null) {
    note = actual === expected ? "二代时刻吻合" : "二代偏差 " + decimal(timeMs(Math.abs(actual - expected))) + " ms";
  }
  return "#" + sample.index + " · " + material(sample.index) + " · " + note;
}

function chooseDefault(samples) {
  return samples.reduce((candidate, sample) => {
    const error = item => {
      if (eventDisagreement(item, "second")) return lastStep;
      const { truth, second } = item.events;
      return Math.abs((truth.recontact ?? 0) - (second.recontact ?? 0));
    };
    return error(sample) > error(candidate) ? sample : candidate;
  });
}

function decode(sample) {
  if (cache.has(sample)) return cache.get(sample);
  const raw = atob(sample.trace);
  const bytes = Uint8Array.from(raw, character => character.charCodeAt(0));
  const view = new DataView(bytes.buffer);
  let offset = 0;
  const traces = Object.fromEntries(arms.map(({ id }) => [
    id,
    Object.fromEntries(Object.entries(channels).map(([key, { size }]) => {
      const series = new Float64Array(size);
      for (let index = 0; index < size; index++, offset += 8) series[index] = view.getFloat64(offset, true);
      return [key, series];
    })),
  ]));
  if (offset !== view.byteLength) throw new Error("Invalid trajectory length");
  cache.set(sample, traces);
  return traces;
}

function activeArms() {
  return arms.filter(arm => armInputs.get(arm.id).checked);
}

function appendRow(body, arm, values) {
  const row = body.insertRow();
  const title = make("th");
  title.scope = "row";
  title.append(make("span", "", "swatch " + arm.id), arm.short);
  row.append(title);
  return values.map(value => {
    const cell = row.insertCell();
    cell.textContent = value;
    return cell;
  });
}

function makeTrack(arm) {
  const track = make("div", undefined, "track");
  const canvas = make("canvas");
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", arm.label + "的第二段接触区间");
  track.append(make("span", arm.short), canvas);
  canvas.addEventListener("click", event => scrub(event, canvas, 0, 0));
  return { track, canvas };
}

const tracks = new Map(arms.map(arm => [arm.id, makeTrack(arm)]));

function renderRows() {
  const readout = byId("readout");
  const eventBody = byId("events");
  const scores = byId("scores");
  const tracksBody = byId("tracks");
  const group = state.group;
  const sample = state.sample;
  const condition = sample.index < 64 ? 0 : 1;
  readout.replaceChildren();
  eventBody.replaceChildren();
  scores.replaceChildren();
  tracksBody.replaceChildren();
  byId("score-context").textContent = group.system + " · 第 " + group.batch + " 批 · " +
    material(sample.index) + " · 4,800 Hz · 整组 64 题";
  for (const arm of activeArms()) {
    const readoutEvent = sample.events[arm.id];
    readoutCells.set(arm.id, appendRow(readout, arm, ["", "", ""]));
    const mismatch = eventDisagreement(sample, arm.id);
    const recontact = eventMs(readoutEvent.recontact) + (mismatch ? " · " + mismatch : "");
    const impulse = readoutEvent.impulse === null ? "—" : decimal(readoutEvent.impulse);
    const cells = appendRow(eventBody, arm, [
      eventMs(readoutEvent.unload), eventMs(readoutEvent.separation),
      readoutEvent.rebound === null ? "—" : decimal(readoutEvent.rebound),
      recontact, impulse + (readoutEvent.censored ? " · 截尾" : ""),
    ]);
    if (mismatch) cells[3].className = "flag";
    const label = eventMs(readoutEvent.recontact) +
      (readoutEvent.censored ? "，观测窗末仍在接触" : readoutEvent.end === null ? "" : "，结束于 " + eventMs(readoutEvent.end) + " ms");
    tracks.get(arm.id).canvas.setAttribute("aria-label", arm.label + "再接触 " + label);
    tracksBody.append(tracks.get(arm.id).track);
  }
  for (const arm of arms.slice(1)) {
    const value = group.scores[arm.id][condition];
    appendRow(scores, arm, [decimal(value.peak, 6), decimal(value.event, 6), value.miss, value.falseAlarm]);
  }
  byId("focus").disabled = activeArms().every(arm => sample.events[arm.id].recontact === null);
}

function setStep(step) {
  state.step = Math.max(state.low, Math.min(state.high, Math.round(step)));
  cursor.value = state.step;
  const label = decimal(timeMs(state.step)) + " ms";
  byId("time").textContent = label;
  cursor.setAttribute("aria-valuetext", label);
  for (const arm of activeArms()) {
    const points = state.traces[arm.id];
    const cells = readoutCells.get(arm.id);
    Object.entries(channels).forEach(([id, config], index) => {
      const value = points[id][state.step];
      cells[index].textContent = value === undefined ? "—" : decimal(value * config.scale, 3);
    });
  }
  queuePaint();
}

function setWindow(low, high, step) {
  state.low = low;
  state.high = high;
  cursor.min = low;
  cursor.max = high;
  byId("time-start").textContent = decimal(timeMs(low), 1);
  byId("time-end").textContent = decimal(timeMs(high), 1);
  byId("reset").disabled = low === 0 && high === lastStep;
  setStep(step);
}

function currentSample() {
  state.sample = state.group.samples.find(sample => sample.index === Number(sampleSelect.value));
  state.traces = decode(state.sample);
  byId("query").textContent = "刚度倍率 " + decimal(state.sample.query[0], 3) +
    " · 阻尼倍率 " + decimal(state.sample.query[1], 3) +
    " · 激励 " + decimal(state.sample.query[2], 3);
  renderRows();
  const { truth, second, third, cut } = state.sample.events;
  setWindow(0, lastStep, truth.recontact ?? second.recontact ?? third.recontact ?? cut.recontact ?? truth.separation ?? 0);
}

function currentGroup() {
  state.group = data.groups.find(group => group.system === systemSelect.value && group.batch === Number(batchSelect.value));
  setOptions(sampleSelect, state.group.samples.map(sample => [sample.index, sampleLabel(sample)]));
  sampleSelect.value = chooseDefault(state.group.samples).index;
  currentSample();
}

function scrub(event, canvas, left, right) {
  const box = canvas.getBoundingClientRect();
  const fraction = (event.clientX - box.left - left) / (box.width - left - right);
  setStep(state.low + fraction * (state.high - state.low));
}

function canvasContext(canvas) {
  const { width, height } = canvas.getBoundingClientRect();
  const ratio = Math.min(2, window.devicePixelRatio || 1);
  if (width === 0 || height === 0) return null;
  const pixelsWide = Math.round(width * ratio);
  const pixelsHigh = Math.round(height * ratio);
  if (canvas.width !== pixelsWide) canvas.width = pixelsWide;
  if (canvas.height !== pixelsHigh) canvas.height = pixelsHigh;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(pixelsWide / width, 0, 0, pixelsHigh / height, 0, 0);
  ctx.clearRect(0, 0, width, height);
  return { ctx, width, height };
}

function stroke(ctx, x1, y1, x2, y2, color, width = 1, dash = []) {
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.setLineDash(dash);
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();
  ctx.setLineDash([]);
}

function xCoordinate(step, left, width) {
  return left + (step - state.low) / (state.high - state.low) * width;
}

function paintTrack(arm) {
  const canvas = tracks.get(arm.id).canvas;
  const context = canvasContext(canvas);
  if (!context) return;
  const { ctx, width, height } = context;
  const interval = state.sample.events[arm.id];
  const start = interval.recontact;
  const end = interval.end ?? lastStep;
  const x = step => xCoordinate(step, 1, width - 2);
  const y = height / 2;
  ctx.fillStyle = "#eef3f6";
  ctx.fillRect(0, 0, width, height);
  ctx.save();
  if (start !== null && start <= state.high && end >= state.low) {
    stroke(ctx, x(Math.max(state.low, start)), y, x(Math.min(state.high, end)), y, arm.color, 8);
    if (start >= state.low) {
      stroke(ctx, x(start), 4, x(start), height - 4, arm.color, 2);
    }
    if (interval.censored && end <= state.high) {
      ctx.beginPath();
      ctx.arc(width - 6, y, 4, 0, 2 * Math.PI);
      ctx.fillStyle = "#fff";
      ctx.fill();
      ctx.strokeStyle = arm.color;
      ctx.lineWidth = 2;
      ctx.stroke();
    }
  }
  ctx.restore();
  stroke(ctx, x(state.step), 0, x(state.step), height, "#577083", 1, [3, 2]);
}

function tickStep(span, subdivisions) {
  const ideal = span / subdivisions;
  const base = 10 ** Math.floor(Math.log10(ideal));
  return [1, 2, 2.5, 5, 10].map(value => value * base).find(value => value >= ideal);
}

function paintChart(chart) {
  const context = canvasContext(chart.canvas);
  if (!context) return;
  const { ctx, width, height } = context;
  const armList = activeArms();
  const { scale } = channels[chart.id];
  const left = 52, right = 12, top = 9, bottom = 34;
  const plotWidth = width - left - right, plotHeight = height - top - bottom;
  const x = step => xCoordinate(step, left, plotWidth);
  let low = 0, high = 0;
  for (const { id } of armList) {
    const points = state.traces[id][chart.id];
    for (let step = state.low; step <= state.high && step < points.length; step++) {
      const value = points[step] * scale;
      low = Math.min(low, value);
      high = Math.max(high, value);
    }
  }
  const increment = tickStep(high - low || 1, 4);
  low = Math.floor(low / increment) * increment;
  high = Math.max(increment, Math.ceil(high / increment) * increment);
  const y = value => top + (high - value) / (high - low) * plotHeight;
  const axisFont = "11px system-ui, sans-serif";
  ctx.font = axisFont;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillStyle = "#465c70";
  const places = Math.max(0, Math.ceil(-Math.log10(increment)) + (String(increment).includes("25") ? 1 : 0));
  for (let tick = 0; tick <= Math.round((high - low) / increment); tick++) {
    let value = low + tick * increment;
    if (Math.abs(value) < increment * 1e-8) value = 0;
    stroke(ctx, left, y(value), width - right, y(value), value === 0 ? "#8195a7" : "#e6edf2");
    ctx.fillText(decimal(value, places), left - 7, y(value));
  }
  const tickWidth = tickStep(timeMs(state.high - state.low), width < 460 ? 4 : 6);
  ctx.textAlign = "center";
  const timePlaces = Math.max(0, Math.ceil(-Math.log10(tickWidth)) + (String(tickWidth).includes("25") ? 1 : 0));
  for (let tick = Math.ceil(timeMs(state.low) / tickWidth); tick * tickWidth <= timeMs(state.high); tick++) {
    const time = tick * tickWidth;
    const pos = x(time * data.hz / 1000);
    stroke(ctx, pos, top, pos, top + plotHeight, "#e6edf2");
    ctx.fillText(decimal(time, timePlaces), pos, height - 21);
  }
  ctx.fillText("时间（ms）", left + plotWidth / 2, height - 6);
  ctx.save();
  ctx.beginPath();
  ctx.rect(left, top, plotWidth, plotHeight);
  ctx.clip();
  for (const arm of armList) {
    const points = state.traces[arm.id][chart.id];
    ctx.strokeStyle = arm.color;
    ctx.lineWidth = arm.id === "truth" ? 2.4 : 1.7;
    ctx.setLineDash(arm.dash);
    ctx.beginPath();
    const end = Math.min(state.high, points.length - 1);
    for (let step = state.low; step <= end; step++) {
      if (step === state.low) ctx.moveTo(x(step), y(points[step] * scale));
      else ctx.lineTo(x(step), y(points[step] * scale));
    }
    ctx.stroke();
  }
  for (const arm of armList) {
    const step = state.sample.events[arm.id].recontact;
    if (step === null || step < state.low || step > state.high) continue;
    const value = state.traces[arm.id][chart.id][step];
    if (value === undefined) continue;
    ctx.beginPath();
    ctx.arc(x(step), y(value * scale), 3.4, 0, 2 * Math.PI);
    ctx.fillStyle = arm.color;
    ctx.fill();
  }
  stroke(ctx, x(state.step), top, x(state.step), top + plotHeight, "#60768b", 1, [4, 3]);
  ctx.restore();
}

function queuePaint() {
  if (pendingPaint) return;
  pendingPaint = requestAnimationFrame(() => {
    pendingPaint = 0;
    if (!state.traces) return;
    activeArms().forEach(paintTrack);
    charts.forEach(paintChart);
  });
}

for (const arm of arms) {
  const input = make("input");
  input.type = "checkbox";
  input.checked = true;
  armInputs.set(arm.id, input);
  const label = make("label");
  label.append(input, make("span", "", "swatch " + arm.id), arm.label);
  byId("arms").append(label);
  input.addEventListener("change", () => {
    if (!activeArms().length) input.checked = true;
    renderRows();
    setStep(state.step);
  });
}
for (const chart of charts) {
  chart.canvas.addEventListener("click", event => scrub(event, chart.canvas, 52, 12));
}
const sizeObserver = new ResizeObserver(queuePaint);
charts.forEach(chart => sizeObserver.observe(chart.canvas));
tracks.forEach(({ canvas }) => sizeObserver.observe(canvas));
setOptions(systemSelect, systems.map(value => [value, value]));
setOptions(batchSelect, batches.map(value => [value, "第 " + value + " 批"]));
systemSelect.addEventListener("change", currentGroup);
batchSelect.addEventListener("change", currentGroup);
sampleSelect.addEventListener("change", currentSample);
cursor.addEventListener("input", () => setStep(Number(cursor.value)));
byId("focus").addEventListener("click", () => {
  const onsets = activeArms().map(arm => state.sample.events[arm.id].recontact).filter(step => step !== null);
  if (!onsets.length) return;
  const before = Math.round(data.hz * 0.015);
  const after = Math.round(data.hz * 0.035);
  setWindow(Math.max(0, Math.min(...onsets) - before), Math.min(lastStep, Math.max(...onsets) + after), Math.min(...onsets));
});
byId("reset").addEventListener("click", () => setWindow(0, lastStep, state.step));
for (const arm of ["second", "third"]) {
  byId("strict-" + arm).textContent = data.strict[arm] + " / " + data.cells;
}
const sampleCount = data.groups.reduce((total, group) => total + group.samples.length, 0);
byId("coverage").textContent = sampleCount + " 条导出审查样本 · 4,800 Hz · 每条 320 ms";
currentGroup();
"""


def csp_hash(block):
    return b64encode(sha256(block.encode("utf-8")).digest()).decode("ascii")


def main():
    serialized = json.dumps(payload(), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    for character in "<>&\u2028\u2029":
        serialized = serialized.replace(character, f"\\u{ord(character):04x}")
    document = (
        HTML.replace("__STYLE__", STYLE)
        .replace("__SCRIPT__", SCRIPT)
        .replace("__STYLE_HASH__", csp_hash(STYLE))
        .replace("__SCRIPT_HASH__", csp_hash(SCRIPT))
        .replace("__DATA__", serialized)
    )
    (RESULTS / "viewer.html").write_text(document, encoding="utf-8")


if __name__ == "__main__":
    main()
