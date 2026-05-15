<template>
  <section id="results" class="section">
    <div class="section-header">
      <h2>Сравнение с другими методами</h2>
    </div>

    <div v-if="!ready" class="loading">Загрузка данных…</div>

    <template v-else>
      <div class="main-grid">

        <div class="card">
          <div class="card-head">
            <span class="card-title">Средняя корреляция рынка</span>
          </div>
          <div ref="meanEl" class="chart" />
        </div>

        <div class="card">
          <div class="card-head">
            <span class="card-title">Корреляция GAZP — ROSN</span>
          </div>
          <div ref="pairEl" class="chart" />
        </div>

        <div class="card card-tall">
          <div class="card-head">
            <span class="card-title">Ошибки прогноза (MAE)</span>
          </div>
          <div ref="maeEl" class="chart" />
          <div class="card-hint">Чем ниже линия — тем точнее метод · стресс 2026 · h = 20</div>
        </div>

      </div>
    </template>
  </section>
</template>

<script setup lang="ts">
import { ref, computed, watch, onMounted, nextTick } from 'vue'
import Plotly from 'plotly.js-dist-min'
import { triuToMatrix, orderBySector } from '../data/types'
import type { PredictionsData, Triu } from '../data/types'

const meanEl = ref<HTMLElement>()
const pairEl = ref<HTMLElement>()
const maeEl  = ref<HTMLElement>()

const horizon = ref<5|20>(20)
const period  = ref<'calm'|'stress'>('stress')

const PAIR = { a: 'GAZP', b: 'ROSN' }

type Cache = Record<5|20, PredictionsData|null>
const cache = ref<Cache>({ 5: null, 20: null })

async function fetchData(h: 5|20) {
  if (cache.value[h]) return
  try {
    const r = await fetch(`${import.meta.env.BASE_URL ?? '/'}data/predictions_h${h}.json`)
    if (!r.ok) return
    const json = await r.json() as PredictionsData
    for (const pd of [json.calm, json.stress] as any[]) {
      if (pd && "TGCN-D'''" in pd) { pd['TGCN'] = pd["TGCN-D'''"]; delete pd["TGCN-D'''"] }
    }
    cache.value[h] = json
  } catch {}
}

const ready   = computed(() => !!cache.value[horizon.value])
const curData = computed(() => cache.value[horizon.value])

const MONTHS = ['янв','фев','мар','апр','май','июн','июл','авг','сен','окт','ноя','дек']
function fmtDate(iso: string) {
  if (!iso) return ''
  const [,m,d] = iso.split('-')
  return `${parseInt(d)} ${MONTHS[parseInt(m)-1]}`
}

function mae(a: Triu, b: Triu) {
  if (!a.length || !b.length) return 0
  return a.reduce((s,v,i) => s + Math.abs(v - b[i]), 0) / a.length
}

function triuIdx(tickerA: string, tickerB: string): number {
  const tickers = curData.value?.meta.tickers ?? []
  let i = tickers.indexOf(tickerA), j = tickers.indexOf(tickerB)
  if (i < 0 || j < 0) return -1
  if (i > j) [i, j] = [j, i]
  const N = tickers.length
  let idx = 0
  for (let k = 0; k < i; k++) idx += N - 1 - k
  return idx + (j - i - 1)
}

const LAYOUT_BASE = {
  paper_bgcolor: 'transparent', plot_bgcolor: 'transparent',
  margin: { t: 8, r: 10, b: 36, l: 44 },
  font: { family: "'IBM Plex Mono', monospace" },
  xaxis: { color: '#4a6080', gridcolor: '#0f2040', tickfont: { size: 10, family: "'IBM Plex Mono'" }, nticks: 7 },
  yaxis: { color: '#4a6080', gridcolor: '#0f2040', tickfont: { size: 10, family: "'IBM Plex Mono'" } },
  legend: { font: { size: 12, color: '#94a3b8', family: "'Manrope', sans-serif" }, orientation: 'h' as const, y: -0.14 },
}
const LAYOUT_MAE = {
  ...LAYOUT_BASE,
  legend: { ...LAYOUT_BASE.legend, y: -0.14, font: { ...LAYOUT_BASE.legend.font, size: 10 } },
}
const PLOT_CFG = { responsive: true, displayModeBar: false }

function drawMean() {
  if (!meanEl.value || !curData.value) return
  const pd = (curData.value as any)[period.value]
  if (!pd) return
  const fmtDates = pd.dates.map(fmtDate)
  const avg = (arr: Triu) => arr.reduce((s,v)=>s+v,0)/(arr.length||1)
  const actMean  = pd.actual.map((t:Triu) => avg(t))
  const tgcnMean = pd['TGCN'].map((t:Triu) => avg(t))
  const lwMean   = pd['Ledoit-Wolf'].map((t:Triu) => avg(t))
  Plotly.react(meanEl.value, [
    { x: fmtDates, y: actMean,  name: 'Факт',        mode: 'lines', line: { color: '#e2e8f0', width: 2 } },
    { x: fmtDates, y: tgcnMean, name: 'TGCN',        mode: 'lines', line: { color: '#10b981', width: 2 } },
    { x: fmtDates, y: lwMean,   name: 'Ledoit-Wolf', mode: 'lines', line: { color: '#eab308', width: 1.5 } },
  ], { ...LAYOUT_BASE }, PLOT_CFG)
}

function drawPair() {
  if (!pairEl.value || !curData.value) return
  const pd = (curData.value as any)[period.value]
  if (!pd) return
  const idx = triuIdx(PAIR.a, PAIR.b)
  if (idx < 0) return
  const fmtDates = pd.dates.map(fmtDate)
  Plotly.react(pairEl.value, [
    { x: fmtDates, y: pd.actual.map((t:Triu)=>t[idx]),         name: 'Факт',        mode: 'lines', line: { color: '#e2e8f0', width: 2 } },
    { x: fmtDates, y: pd['TGCN'].map((t:Triu)=>t[idx]),        name: 'TGCN',        mode: 'lines', line: { color: '#10b981', width: 2 } },
    { x: fmtDates, y: pd['Ledoit-Wolf'].map((t:Triu)=>t[idx]), name: 'Ledoit-Wolf', mode: 'lines', line: { color: '#eab308', width: 1.5 } },
  ], { ...LAYOUT_BASE }, PLOT_CFG)
}

const METHODS = [
  { key: 'TGCN',        color: '#10b981', width: 2.5 },
  { key: 'Rolling-60',  color: '#ef4444', width: 1.5 },
  { key: 'EWMA-60',     color: '#f97316', width: 1.5 },
  { key: 'Ledoit-Wolf', color: '#eab308', width: 1.5 },
]
function drawMAE() {
  if (!maeEl.value || !curData.value) return
  const pd = (curData.value as any)[period.value]
  if (!pd) return
  const fmtDates = pd.dates.map(fmtDate)
  const traces = METHODS.map(m => ({
    x: fmtDates,
    y: pd.actual.map((_:any, i:number) => mae(pd[m.key][i] ?? [], pd.actual[i] ?? [])),
    name: m.key, mode: 'lines' as const,
    line: { color: m.color, width: m.width },
    hovertemplate: `${m.key}: %{y:.4f}<extra></extra>`,
  }))
  Plotly.react(maeEl.value, traces, { ...LAYOUT_MAE }, PLOT_CFG)
}

function redrawAll() {
  nextTick(() => { drawMean(); drawPair(); drawMAE() })
}

watch([period, horizon, curData], redrawAll)

onMounted(async () => {
  await fetchData(20)
  redrawAll()
  window.addEventListener('resize', redrawAll)
})
</script>

<style scoped>
section { justify-content: flex-start !important; }
.loading { color: var(--muted); font-size: 0.85rem; text-align: center; margin-top: 2rem; }

.main-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  grid-template-rows: 1fr 1fr;
  gap: 0.75rem;
  flex: 1;
  min-height: 0;
}
.card {
  border: 1px solid var(--border); border-radius: 8px;
  background: var(--surface); padding: 0.55rem 0.75rem;
  display: flex; flex-direction: column; min-height: 0; overflow: hidden;
}
.card-tall { grid-row: 1 / 3; grid-column: 2; }
.card-head { display: flex; align-items: center; gap: 0.75rem; margin-bottom: 0.25rem; flex-shrink: 0; }
.card-title { font-size: 0.82rem; font-weight: 600; color: var(--text); font-family: var(--display); }
.card-hint  { font-size: 0.6rem; color: var(--muted-2); flex-shrink: 0; margin-top: 0.2rem; }
.chart { flex: 1; min-height: 0; }
</style>
