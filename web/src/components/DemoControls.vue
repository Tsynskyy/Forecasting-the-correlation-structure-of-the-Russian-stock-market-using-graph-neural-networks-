<template>
  <div class="controls">
    <span class="label">Горизонт прогноза</span>
    <div class="toggle">
      <button v-for="h in [5, 20] as const" :key="h"
        :class="['btn', { active: horizon === h }]"
        @click="horizon = h">
        {{ h }} дней вперёд
      </button>
    </div>
    <div v-if="loading" class="status">Загрузка…</div>
    <div v-if="error"   class="status err">{{ error }}</div>
  </div>
</template>

<script setup lang="ts">
import { horizon, loading, error } from '../data/useData'
</script>

<style scoped>
.controls {
  display: flex;
  align-items: center;
  gap: 0.75rem;
  padding: 0.6rem 1rem;
  border: 1px solid var(--border);
  border-radius: 8px;
  background: var(--surface);
  flex-shrink: 0;
}
.label {
  font-size: 0.72rem;
  color: var(--muted);
  white-space: nowrap;
}
.toggle {
  display: inline-flex;
  border: 1px solid var(--border);
  border-radius: 6px;
  overflow: hidden;
}
.btn {
  padding: 0.45rem 1.1rem;
  background: transparent;
  border: none;
  border-right: 1px solid var(--border);
  color: var(--muted);
  font-family: var(--display);
  font-size: 0.82rem;
  font-weight: 500;
  cursor: pointer;
  transition: background 0.15s, color 0.15s;
  white-space: nowrap;
}
.btn:last-child { border-right: none; }
.btn:hover:not(.active) { color: var(--text); background: rgba(59,130,246,0.06); }
.btn.active {
  background: rgba(59,130,246,0.18);
  color: var(--text);
}
.status { font-size: 0.72rem; color: var(--muted); margin-left: auto; }
.status.err { color: var(--red); }
</style>
