<script setup>
import { computed, ref } from 'vue'
import DigitCanvas from './DigitCanvas.vue'

const props = defineProps({
  samples: { type: Array, default: () => [] },
  selectedId: { type: String, default: '' },
})

const emit = defineEmits(['select'])

const activeLabel = ref('all')
const labels = Array.from({ length: 10 }, (_, index) => index)

const counts = computed(() => {
  const result = new Map()
  props.samples.forEach((sample) => {
    result.set(sample.true_label, (result.get(sample.true_label) ?? 0) + 1)
  })
  return result
})

const visibleSamples = computed(() =>
  activeLabel.value === 'all'
    ? props.samples
    : props.samples.filter((sample) => sample.true_label === activeLabel.value),
)

function choose(label) {
  activeLabel.value = label
}
</script>

<template>
  <section class="card">
    <header class="card-header">
      <h2 class="card-title">测试样本</h2>
      <span class="card-hint">共 {{ samples.length }} 个</span>
    </header>
    <div class="chips">
      <button
        type="button"
        class="chip"
        :class="{ 'is-active': activeLabel === 'all' }"
        @click="choose('all')"
      >
        全部
      </button>
      <button
        v-for="label in labels"
        :key="label"
        type="button"
        class="chip"
        :class="{ 'is-active': activeLabel === label }"
        @click="choose(label)"
      >
        {{ label }}
        <span class="muted">({{ counts.get(label) ?? 0 }})</span>
      </button>
    </div>
    <div class="pixel-grid">
      <button
        v-for="sample in visibleSamples"
        :key="sample.sample_id"
        type="button"
        class="pixel-item"
        :class="{ 'is-active': sample.sample_id === selectedId }"
        :title="`${sample.sample_id} · 真实标签 ${sample.true_label}`"
        @click="emit('select', sample)"
      >
        <DigitCanvas :values="sample.values" :size="40" />
        <span class="pixel-label">{{ sample.sample_id.split(':')[1] }}</span>
      </button>
    </div>
  </section>
</template>
