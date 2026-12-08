<script setup>
import DigitCanvas from './DigitCanvas.vue'

defineProps({
  sample: { type: Object, default: null },
})
</script>

<template>
  <div v-if="sample" class="preview">
    <DigitCanvas :values="sample.values" :size="176" />
    <div class="preview-meta">
      <span class="muted">样本编号</span>
      <span class="mono">{{ sample.sample_id }}</span>
      <span class="muted">真实标签</span>
      <span class="true-label">{{ sample.true_label }}</span>
    </div>
  </div>
  <p v-else class="muted">请先在左侧选择一个测试样本。</p>
</template>
