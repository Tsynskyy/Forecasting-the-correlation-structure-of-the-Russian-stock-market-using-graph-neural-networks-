<template>
  <section id="demo" class="section demo-section">
    <div class="section-header">
      <h2>Прогноз рынка</h2>
    </div>
    <div class="demo-root">
      <DemoControls />
      <div class="demo-grid">
        <DemoGraph />
        <DemoDrilldown />
      </div>
    </div>
  </section>
</template>

<script setup lang="ts">
import DemoControls  from './DemoControls.vue'
import DemoGraph     from './DemoGraph.vue'
import DemoDrilldown from './DemoDrilldown.vue'
</script>

<style scoped>
.demo-section { justify-content: flex-start !important; }

.demo-root {
  width: 100%;
  display: flex;
  flex-direction: column;
  gap: 0.6rem;
  flex: 1;
  min-height: 0;
}
.demo-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 0.75rem;
  flex: 1;
  min-height: 0;
}
@media (max-width: 980px) {
  .demo-grid { grid-template-columns: 1fr; }
}
</style>

