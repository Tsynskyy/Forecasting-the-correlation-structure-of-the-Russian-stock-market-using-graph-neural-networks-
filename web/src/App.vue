<template>
  <div class="app">
    <Transition :name="transitionName">
      <component :is="slides[idx]" :key="idx" class="slide" />
    </Transition>

    <button v-if="idx > 0"          class="nav-btn nav-left"  @click="go(idx - 1)">←</button>
    <button v-if="idx < SLIDES - 1" class="nav-btn nav-right" @click="go(idx + 1)">→</button>

    <div class="nav-dots">
      <span v-for="i in SLIDES" :key="i"
            :class="['dot', { active: idx === i - 1 }]"
            @click="go(i - 1)" />
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted, onUnmounted } from 'vue'
import SectionResults from './components/SectionResults.vue'
import SectionDemo    from './components/SectionDemo.vue'

const slides = [SectionResults, SectionDemo]
const SLIDES = slides.length
const idx = ref(0)
const dir = ref(1)

const transitionName = ref('slide-fwd')

function go(to: number) {
  if (to === idx.value) return
  dir.value = to > idx.value ? 1 : -1
  transitionName.value = dir.value === 1 ? 'slide-fwd' : 'slide-bwd'
  idx.value = to
}

function onKey(e: KeyboardEvent) {
  if (e.key === 'ArrowRight') go(Math.min(idx.value + 1, SLIDES - 1))
  if (e.key === 'ArrowLeft')  go(Math.max(idx.value - 1, 0))
}

onMounted(()  => window.addEventListener('keydown', onKey))
onUnmounted(() => window.removeEventListener('keydown', onKey))
</script>

<style>
html, body, #app { height: 100%; overflow: hidden; }

.app {
  position: relative;
  width: 100vw;
  height: 100vh;
  overflow: hidden;
}

.slide {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
}

.slide-fwd-enter-active {
  transition: transform 0.5s 0.12s cubic-bezier(0.4, 0, 0.2, 1),
              opacity   0.5s 0.12s ease,
              filter    0.5s 0.12s ease;
}
.slide-fwd-leave-active {
  transition: transform 0.35s cubic-bezier(0.4, 0, 0.2, 1),
              opacity   0.3s ease,
              filter    0.3s ease;
}
.slide-fwd-enter-from {
  transform: translateX(80px);
  opacity: 0;
  filter: blur(6px);
}
.slide-fwd-leave-to {
  transform: translateX(-80px);
  opacity: 0;
  filter: blur(6px);
}

.slide-bwd-enter-active {
  transition: transform 0.5s 0.12s cubic-bezier(0.4, 0, 0.2, 1),
              opacity   0.5s 0.12s ease,
              filter    0.5s 0.12s ease;
}
.slide-bwd-leave-active {
  transition: transform 0.35s cubic-bezier(0.4, 0, 0.2, 1),
              opacity   0.3s ease,
              filter    0.3s ease;
}
.slide-bwd-enter-from {
  transform: translateX(-80px);
  opacity: 0;
  filter: blur(6px);
}
.slide-bwd-leave-to {
  transform: translateX(80px);
  opacity: 0;
  filter: blur(6px);
}

.nav-btn {
  position: fixed;
  top: 50%;
  transform: translateY(-50%);
  z-index: 200;
  background: rgba(10, 22, 40, 0.7);
  border: 1px solid var(--border-2);
  color: var(--muted);
  font-size: 1.2rem;
  width: 2.4rem; height: 2.4rem;
  border-radius: 50%;
  cursor: pointer;
  display: flex; align-items: center; justify-content: center;
  transition: color 0.15s, border-color 0.15s, background 0.15s;
  backdrop-filter: blur(4px);
}
.nav-btn:hover {
  color: var(--text);
  border-color: var(--accent);
  background: rgba(59, 130, 246, 0.12);
}
.nav-left  { left:  1.5rem; }
.nav-right { right: 1.5rem; }

.nav-dots {
  position: fixed;
  bottom: 1.25rem;
  left: 50%;
  transform: translateX(-50%);
  display: flex; gap: 0.5rem;
  z-index: 200;
}
.dot {
  width: 6px; height: 6px;
  border-radius: 50%;
  background: var(--muted);
  cursor: pointer;
  transition: background 0.2s, transform 0.2s;
}
.dot.active {
  background: var(--accent);
  transform: scale(1.4);
}
</style>
