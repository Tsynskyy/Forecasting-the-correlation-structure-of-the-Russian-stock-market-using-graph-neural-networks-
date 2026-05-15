<template>
  <div class="heatmap-wrap">
    <div class="heatmap-header">
      <h3>Корреляционная матрица 29 × 29</h3>
      <p class="heatmap-desc">
        Каждая клетка — коэффициент корреляции ρ между двумя акциями
        (от −1 до +1). Синий — сильная положительная связь (акции двигаются вместе),
        тёмный — нет связи, красный — обратная.
        Акции сгруппированы по секторам — блоки на диагонали.
        Кликни на клетку чтобы выбрать акцию и увидеть детали ниже.
      </p>
      <div class="heatmap-legend">
        <span class="leg-text">{{ legendLabel }}</span>
        <span class="leg-bar" :style="{ background: legendGradient }" />
        <span class="leg-min">{{ legendMin.toFixed(2) }}</span>
        <span class="leg-max">{{ legendMax.toFixed(2) }}</span>
      </div>
    </div>
    <svg ref="svgEl" class="heatmap-svg" />
  </div>
</template>

<script setup lang="ts">
import { ref, computed, watch, onMounted, nextTick } from 'vue'
import * as d3 from 'd3'
import {
  data, currentMatrix, view, tickers, selectedTicker,
} from '../data/useData'
import { orderBySector } from '../data/types'

const svgEl = ref<SVGSVGElement>()

const ordered = computed(() => {
  if (!data.value) return []
  return orderBySector(tickers.value, data.value.meta.sectors)
})
const order = computed<number[]>(() => {
  const t = tickers.value
  return ordered.value.map(name => t.indexOf(name))
})

const legendLabel = computed(() =>
  view.value === 'error' ? '|pred − actual|' : 'ρ (корреляция)')
const legendMin = computed(() => view.value === 'error' ? 0 : -1)
const legendMax = computed(() => view.value === 'error' ? 0.5 :  1)
const legendGradient = computed(() => view.value === 'error'
  ? 'linear-gradient(to right, #03070f, #f59e0b, #ef4444)'
  : 'linear-gradient(to right, #1d4ed8, #0f1e35, #ef4444)')

function colorFor(v: number): string {
  if (view.value === 'error') {
    const s = d3.scaleSequential(d3.interpolateInferno).domain([0, 0.5])
    return s(Math.min(v, 0.5))
  }
  const s = d3.scaleDiverging(d3.interpolateRdBu).domain([1, 0, -1])
  return s(v)
}

function draw() {
  if (!svgEl.value || !data.value) return
  const svg = d3.select(svgEl.value)
  svg.selectAll('*').remove()

  const M = currentMatrix.value
  if (!M.length) return

  const names = ordered.value
  const idx   = order.value
  const sectors = data.value.meta.sectors
  const sectorColors = data.value.meta.sector_colors

  const N = names.length

  const W = svgEl.value.clientWidth  || 520
  const H = W 
  const margin = { top: 60, right: 12, bottom: 12, left: 60 }
  const inner = Math.min(W - margin.left - margin.right,
                         H - margin.top  - margin.bottom)
  const cell = inner / N

  const g = svg.append('g')
    .attr('transform', `translate(${margin.left},${margin.top})`)

  g.append('g').selectAll('text.row-label').data(names).join('text')
    .attr('class', 'row-label')
    .attr('x', -4).attr('y', (_, i) => i * cell + cell / 2)
    .attr('text-anchor', 'end').attr('dominant-baseline', 'middle')
    .attr('font-size', Math.min(10, cell - 1))
    .attr('font-family', "'IBM Plex Mono'")
    .attr('fill', (d) => sectorColors[sectors[d]] ?? '#94a3b8')
    .text(d => d)

  g.append('g').selectAll('text.col-label').data(names).join('text')
    .attr('class', 'col-label')
    .attr('x', (_, i) => i * cell + cell / 2).attr('y', -4)
    .attr('text-anchor', 'start').attr('dominant-baseline', 'middle')
    .attr('font-size', Math.min(10, cell - 1))
    .attr('font-family', "'IBM Plex Mono'")
    .attr('fill', (d) => sectorColors[sectors[d]] ?? '#94a3b8')
    .attr('transform', (_, i) => `rotate(-55, ${i * cell + cell / 2}, -4)`)
    .text(d => d)

  const cellsData: { i: number; j: number; v: number; ti: string; tj: string }[] = []
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      cellsData.push({
        i, j,
        v: M[idx[i]][idx[j]],
        ti: names[i], tj: names[j],
      })
    }
  }

  const cells = g.append('g').selectAll('rect.cell').data(cellsData).join('rect')
    .attr('class', 'cell')
    .attr('x', d => d.j * cell).attr('y', d => d.i * cell)
    .attr('width',  cell).attr('height', cell)
    .attr('fill',   d => colorFor(d.v))
    .style('cursor', 'pointer')
    .on('mouseover', function (_, d) {
      d3.select(this).attr('stroke', '#e2e8f0').attr('stroke-width', 1.2).raise()
      showTooltip(d)
    })
    .on('mouseout', function () {
      d3.select(this).attr('stroke', null)
      hideTooltip()
    })
    .on('click', (_, d) => {
      selectedTicker.value = d.ti === selectedTicker.value ? null : d.ti
    })

  if (selectedTicker.value) {
    const k = names.indexOf(selectedTicker.value)
    if (k >= 0) {
      g.append('rect')
        .attr('x', 0).attr('y', k * cell)
        .attr('width', N * cell).attr('height', cell)
        .attr('fill', 'none').attr('stroke', '#3b82f6').attr('stroke-width', 1.5)
        .attr('pointer-events', 'none')
      g.append('rect')
        .attr('x', k * cell).attr('y', 0)
        .attr('width', cell).attr('height', N * cell)
        .attr('fill', 'none').attr('stroke', '#3b82f6').attr('stroke-width', 1.5)
        .attr('pointer-events', 'none')
    }
  }

  const sectorBoundaries: number[] = []
  for (let i = 1; i < N; i++) {
    if (sectors[names[i]] !== sectors[names[i - 1]]) sectorBoundaries.push(i)
  }
  for (const i of sectorBoundaries) {
    g.append('line')
      .attr('x1', 0).attr('x2', N * cell).attr('y1', i * cell).attr('y2', i * cell)
      .attr('stroke', '#1a3050').attr('stroke-width', 1)
    g.append('line')
      .attr('y1', 0).attr('y2', N * cell).attr('x1', i * cell).attr('x2', i * cell)
      .attr('stroke', '#1a3050').attr('stroke-width', 1)
  }
}

const tipEl = ref<HTMLDivElement | null>(null)
function showTooltip(d: { ti: string; tj: string; v: number }) {
  if (!tipEl.value || !svgEl.value) return
  const rect = svgEl.value.getBoundingClientRect()
  tipEl.value.textContent = `${d.ti} ↔ ${d.tj}: ${d.v.toFixed(3)}`
  tipEl.value.style.display = 'block'
  tipEl.value.style.left = `${rect.left + 8}px`
  tipEl.value.style.top  = `${rect.top  + 8}px`
}
function hideTooltip() {
  if (tipEl.value) tipEl.value.style.display = 'none'
}

onMounted(() => {
  const el = document.createElement('div')
  el.className = 'heatmap-tip'
  document.body.appendChild(el)
  tipEl.value = el
  nextTick(draw)
  window.addEventListener('resize', () => nextTick(draw))
})
watch([currentMatrix, ordered, view, selectedTicker], () => nextTick(draw))
</script>

<style scoped>
.heatmap-wrap {
  border: 1px solid var(--border);
  border-radius: 8px;
  background: var(--surface);
  padding: 1rem 1.25rem;
}
.heatmap-header { margin-bottom: 0.75rem; }
.heatmap-header h3 { margin-bottom: 0.4rem; font-size: 0.85rem; }
.heatmap-desc {
  font-size: 0.7rem; color: var(--muted); line-height: 1.5;
  margin-bottom: 0.5rem;
}
.heatmap-legend {
  display: flex; align-items: center; gap: 0.5rem;
  font-size: 0.7rem; color: var(--muted);
}
.leg-bar {
  flex: 1;
  height: 8px; border-radius: 2px;
  border: 1px solid var(--border);
  max-width: 220px;
}
.leg-text { color: var(--text); margin-right: 0.5rem; }
.leg-min, .leg-max { font-family: var(--mono); }
.heatmap-svg { width: 100%; height: 340px; }
</style>

<style>
.heatmap-tip {
  position: fixed;
  display: none;
  z-index: 1000;
  pointer-events: none;
  padding: 0.4rem 0.7rem;
  background: rgba(6,13,26,0.95);
  border: 1px solid var(--border-2);
  color: var(--text);
  font-family: var(--mono);
  font-size: 0.78rem;
  border-radius: 4px;
}
</style>
