<template>
  <div class="graph-wrap">
    <svg ref="svgEl" class="graph-svg" />
    <div class="graph-meta">
      <div class="meta-item">
        <span class="meta-val">{{ edgeCount }}</span>
        <span class="meta-lbl">рёбер</span>
      </div>
      <div class="meta-item">
        <span class="meta-val">{{ avgEdgeStrength }}</span>
        <span class="meta-lbl">средн. |ρ|</span>
      </div>
      <div class="meta-legend">
        <div v-for="(col, sec) in sectorColorsShown" :key="sec" class="leg-item">
          <span class="leg-dot" :style="{ background: col }" />{{ sec }}
        </div>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, computed, watch, onMounted, nextTick } from 'vue'
import * as d3 from 'd3'
import { data, currentMatrix, view, tickers, selectedTicker } from '../data/useData'

const svgEl = ref<SVGSVGElement>()
const topK = 8

const sectorColorsShown = computed(() => data.value?.meta.sector_colors ?? {})
const sectorFor = (t: string) => data.value?.meta.sectors?.[t] ?? 'Прочие'

const edges = computed(() => {
  const M = currentMatrix.value
  if (!M.length) return []
  const N = M.length
  const set = new Set<string>()
  const out: { i: number; j: number; v: number }[] = []
  for (let i = 0; i < N; i++) {
    const row = M[i]
      .map((v, j) => ({ j, v: Math.abs(v) }))
      .filter(d => d.j !== i)
      .sort((a, b) => b.v - a.v)
      .slice(0, topK)
    for (const { j, v } of row) {
      if (view.value === 'error' && v < 0.02) continue
      const key = i < j ? `${i}-${j}` : `${j}-${i}`
      if (!set.has(key)) {
        set.add(key)
        out.push({ i, j, v: M[i][j] })
      }
    }
  }
  return out
})

const edgeCount = computed(() => edges.value.length)
const avgEdgeStrength = computed(() => {
  if (!edges.value.length) return '—'
  const m = edges.value.reduce((s, e) => s + Math.abs(e.v), 0) / edges.value.length
  return m.toFixed(2)
})

function edgeColor(v: number): string {
  if (view.value === 'error') {
    const a = Math.min(Math.abs(v) / 0.4, 1)
    return d3.interpolateInferno(0.3 + a * 0.6)
  }
  if (v >= 0) return d3.interpolateBlues(0.3 + Math.min(v, 1) * 0.6)
  return d3.interpolateOranges(0.3 + Math.min(-v, 1) * 0.6)
}
function edgeWidth(v: number): number {
  const a = Math.min(Math.abs(v), 1)
  return view.value === 'error' ? 0.8 + a * 6 : 0.6 + a * 3
}

let sim: d3.Simulation<any, any> | null = null

function draw() {
  if (!svgEl.value || !data.value) return
  const svg = d3.select(svgEl.value)
  svg.selectAll('*').remove()

  const W = svgEl.value.clientWidth  || 520
  const H = svgEl.value.clientHeight || 460
  const names = tickers.value
  const N = names.length
  if (!N) return

  const nodes = names.map((id, i) => ({
    id, i,
    sector: sectorFor(id),
    x: W / 2 + Math.cos(2 * Math.PI * i / N) * 280,
    y: H / 2 + Math.sin(2 * Math.PI * i / N) * 280,
  }))

  const links = edges.value.map(e => ({
    source: nodes[e.i], target: nodes[e.j], value: e.v,
  }))

  sim?.stop()
  sim = d3.forceSimulation(nodes as any)
    .force('link', d3.forceLink(links).id((d: any) => d.i)
      .distance((d: any) => (1.05 - Math.min(Math.abs(d.value), 1)) * 180 + 50)
      .strength(0.4))
    .force('charge', d3.forceManyBody().strength(-400))
    .force('center', d3.forceCenter(W / 2, H / 2))
    .force('collision', d3.forceCollide(32))

  const g = svg.append('g')

  const linkSel = g.append('g').selectAll('line').data(links).join('line')
    .attr('stroke', d => edgeColor(d.value))
    .attr('stroke-width', d => edgeWidth(d.value))
    .attr('stroke-opacity', 0.55)

  const colors = data.value.meta.sector_colors
  const node = g.append('g').selectAll('g').data(nodes).join('g')
    .style('cursor', 'pointer')
    .on('click', (_, d: any) => {
      selectedTicker.value = d.id === selectedTicker.value ? null : d.id
    })
    .call(
      d3.drag<any, any>()
        .on('start', (e, d) => { if (!e.active) sim!.alphaTarget(0.3).restart(); d.fx = d.x; d.fy = d.y })
        .on('drag',  (e, d) => { d.fx = e.x; d.fy = e.y })
        .on('end',   (e, d) => { if (!e.active) sim!.alphaTarget(0); d.fx = null; d.fy = null })
    )

  node.append('circle')
    .attr('r', 22)
    .attr('fill', (d: any) => colors[d.sector] ?? '#475569')
    .attr('fill-opacity', 0.18)
    .attr('stroke', (d: any) => colors[d.sector] ?? '#475569')
    .attr('stroke-width', 1.5)

  node.append('text')
    .text((d: any) => d.id)
    .attr('text-anchor', 'middle').attr('dominant-baseline', 'middle')
    .attr('fill', '#e2e8f0')
    .attr('font-size', 11)
    .attr('font-family', "'IBM Plex Mono', monospace")
    .attr('font-weight', 500)
    .attr('pointer-events', 'none')

  function highlight() {
    const sel = selectedTicker.value
    node.select('circle')
      .attr('stroke-width', (d: any) => d.id === sel ? 3 : 1.5)
      .attr('fill-opacity', (d: any) => sel ? (d.id === sel ? 0.45 : 0.10) : 0.18)
    linkSel
      .attr('stroke-opacity', (d: any) =>
        sel ? (d.source.id === sel || d.target.id === sel ? 0.85 : 0.10) : 0.55)
  }
  highlight()
  watchSel = highlight

  sim.on('tick', () => {
    linkSel
      .attr('x1', (d: any) => d.source.x).attr('y1', (d: any) => d.source.y)
      .attr('x2', (d: any) => d.target.x).attr('y2', (d: any) => d.target.y)
    node.attr('transform', (d: any) => `translate(${d.x},${d.y})`)
  })
}

let watchSel: () => void = () => {}

onMounted(() => {
  nextTick(draw)
  window.addEventListener('resize', () => nextTick(draw))
})
watch([currentMatrix, view, tickers], () => nextTick(draw))
watch(selectedTicker, () => watchSel())
</script>

<style scoped>
.graph-wrap {
  border: 1px solid var(--border);
  border-radius: 8px;
  background: var(--surface);
  padding: 1rem 1.25rem;
  display: flex; flex-direction: column;
  height: 100%;
  min-height: 0;
}
.graph-svg {
  flex: 1;
  width: 100%;
  min-height: 0;
  border: 1px solid var(--border);
  border-radius: 6px;
  background: var(--surface);
}
.graph-meta {
  display: flex; align-items: center; gap: 1.5rem;
  margin-top: 0.75rem; flex-wrap: wrap;
}
.meta-item { display: flex; flex-direction: column; }
.meta-val {
  font-family: var(--display);
  font-size: 1.3rem; font-weight: 700;
  color: var(--accent); line-height: 1;
}
.meta-lbl  { font-size: 0.68rem; color: var(--muted); }
.meta-hint { font-size: 0.68rem; color: var(--muted-2); }
.meta-legend {
  display: flex; flex-wrap: wrap; gap: 0.6rem 1rem;
  font-size: 0.68rem; color: var(--muted);
}
.leg-item { display: flex; align-items: center; gap: 0.35rem; }
.leg-dot {
  width: 8px; height: 8px; border-radius: 50%;
}
</style>
