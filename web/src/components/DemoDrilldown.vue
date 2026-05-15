<template>
  <div class="drill-wrap">
    <div v-if="!selectedTicker" class="drill-empty" />

    <template v-else-if="info">
      <div class="drill-head">
        <span class="t-name" :style="{ color: info.color }">{{ info.ticker }}</span>
        <span class="t-sector" :style="{ background: info.color + '22', color: info.color }">
          {{ info.sector }}
        </span>
        <span class="t-meta">прогноз модели <b>{{ model }}</b>, {{ currentDate }}</span>
        <button class="drill-close" @click="selectedTicker = null">×</button>
      </div>

      <div class="drill-body">
        <div class="drill-col drill-col-wide">
          <div class="col-head">Прогноз корреляций · {{ model }} · {{ currentDate }}</div>
          <div v-for="row in info.predRows" :key="'p-'+row.t" class="row">
            <span class="dot" :style="{ background: row.color }" />
            <span class="tk">{{ row.t }}</span>
            <span class="bar-wrap"><span class="bar pred" :style="{ width: row.barW + '%' }" /></span>
            <span class="val">{{ row.v.toFixed(3) }}</span>
          </div>
        </div>

        <div class="drill-col">
          <div class="col-head">Сектор</div>
          <div class="sector-tag" :style="{ background: info.color + '22', color: info.color }">
            {{ info.sector }}
          </div>
          <div class="col-head" style="margin-top: 1rem;">Средн. прогноз |ρ|</div>
          <div class="stat-val">{{ info.avgPred.toFixed(3) }}</div>
          <div class="col-head" style="margin-top: 1rem;">Сильнейшая связь</div>
          <div class="stat-val">{{ info.predRows[0]?.t }} · {{ info.predRows[0]?.v.toFixed(3) }}</div>
        </div>
      </div>
    </template>
  </div>
</template>

<script setup lang="ts">
import { computed } from 'vue'
import { data, selectedTicker, tickers, currentDate, model, dateIdx, period } from '../data/useData'
import type { Triu } from '../data/types'
import { triuToMatrix } from '../data/types'

const info = computed(() => {
  const d = data.value
  const sel = selectedTicker.value
  if (!d || !sel) return null
  const N = tickers.value.length
  const ti = tickers.value.indexOf(sel)
  if (ti < 0) return null

  const pd = (d as any)[period.value]
  if (!pd) return null
  const predTriu = pd[model.value]?.[dateIdx.value] as Triu | undefined
  if (!predTriu) return null

  const P = triuToMatrix(predTriu, N)
  const colors  = d.meta.sector_colors
  const sectors = d.meta.sectors
  const sector  = sectors[sel] ?? 'Прочие'
  const color   = colors[sector] ?? '#94a3b8'

  const predAll = tickers.value
    .map((t, j) => ({ t, j, v: P[ti][j] }))
    .filter(r => r.j !== ti)
    .sort((a, b) => Math.abs(b.v) - Math.abs(a.v))

  const predRows = predAll.slice(0, 8).map(r => ({
    t: r.t, v: r.v,
    color: colors[sectors[r.t] ?? 'Прочие'] ?? '#94a3b8',
    barW: Math.min(Math.abs(r.v) * 100, 100),
  }))

  const avgPred = predAll.reduce((s, r) => s + Math.abs(r.v), 0) / predAll.length

  return { ticker: sel, sector, color, predRows, avgPred }
})
</script>

<style scoped>
.drill-wrap {
  border: 1px solid var(--border);
  border-radius: 8px;
  background: var(--surface);
  padding: 1.25rem 1.5rem;
  height: 100%;
  min-height: 0;
  overflow-y: auto;
}
.drill-empty {
  text-align: center;
  color: var(--muted);
  font-size: 0.85rem;
  padding: 1rem 0;
}
.empty-hint { font-family: var(--mono); font-size: 0.78rem; }

.drill-head {
  display: flex; align-items: center; gap: 0.75rem;
  margin-bottom: 1rem;
  padding-bottom: 0.75rem;
  border-bottom: 1px solid var(--border);
}
.t-name {
  font-family: var(--display);
  font-size: 1.4rem;
  font-weight: 700;
  letter-spacing: 0.05em;
}
.t-sector {
  font-size: 0.7rem;
  padding: 0.15rem 0.55rem;
  border-radius: 3px;
  letter-spacing: 0.05em;
}
.t-meta {
  color: var(--muted);
  font-size: 0.72rem;
  margin-left: auto;
}
.t-meta b { color: var(--text); font-weight: 500; }
.drill-close {
  background: none; border: none; color: var(--muted);
  font-size: 1.4rem; line-height: 1; cursor: pointer;
  padding: 0 0.4rem; transition: color 0.15s;
}
.drill-close:hover { color: var(--red); }

.drill-body {
  display: grid;
  grid-template-columns: 1fr 220px;
  gap: 1.25rem;
}
.drill-col-wide { }
.sector-tag {
  display: inline-block;
  font-size: 0.72rem;
  padding: 0.2rem 0.6rem;
  border-radius: 3px;
  letter-spacing: 0.04em;
  margin-bottom: 0.25rem;
}
.stat-val {
  font-family: var(--mono);
  font-size: 0.82rem;
  color: var(--text);
  font-weight: 500;
}
.col-head {
  font-size: 0.7rem;
  letter-spacing: 0.08em;
  color: var(--accent);
  margin-bottom: 0.5rem;
  text-transform: uppercase;
}
.row {
  display: grid;
  grid-template-columns: 12px 50px 1fr 50px;
  align-items: center;
  gap: 0.35rem;
  font-size: 0.78rem;
  padding: 0.25rem 0;
}
.row .dot {
  width: 8px; height: 8px; border-radius: 50%;
}
.row .tk { color: var(--text); }
.row .bar-wrap {
  height: 4px;
  background: var(--bg-dark);
  border-radius: 2px;
  overflow: hidden;
}
.row .bar {
  height: 100%;
  display: block;
  background: var(--accent);
}
.row .val {
  font-family: var(--mono);
  text-align: right;
  color: var(--text);
}

@media (max-width: 900px) {
  .drill-body { grid-template-columns: 1fr; }
}
</style>
