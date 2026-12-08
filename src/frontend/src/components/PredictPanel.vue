<script setup>
import { computed, ref, watch } from 'vue'

const props = defineProps({
  models: { type: Array, default: () => [] },
  sample: { type: Object, default: null },
  result: { type: Object, default: null },
  loading: { type: Boolean, default: false },
})

const emit = defineEmits(['predict'])

const modelId = ref('')

const availableModels = computed(() => props.models.filter((model) => model.available))

const resultName = computed(
  () => props.models.find((model) => model.model_id === props.result?.model_id)?.display_name ?? '',
)

watch(
  availableModels,
  (models) => {
    if (!modelId.value || !models.some((model) => model.model_id === modelId.value)) {
      modelId.value = models[0]?.model_id ?? ''
    }
  },
  { immediate: true },
)

function submit() {
  if (!props.sample || !modelId.value || props.loading) return
  emit('predict', { modelId: modelId.value, values: props.sample.values })
}
</script>

<template>
  <div class="predict-panel">
    <div class="row">
      <select v-model="modelId" class="select" :disabled="!availableModels.length">
        <option v-for="model in availableModels" :key="model.model_id" :value="model.model_id">
          {{ model.display_name }}
        </option>
      </select>
      <button type="button" class="btn btn-primary" :disabled="!sample || loading" @click="submit">
        {{ loading ? '预测中…' : '单模型预测' }}
      </button>
    </div>
    <div v-if="result" class="result-box">
      <div class="preview-meta">
        <span class="muted">预测类别</span>
        <span class="predicted">{{ result.predicted_label }}</span>
      </div>
      <div class="result-divider" />
      <div class="preview-meta">
        <span class="muted">{{ resultName || result.model_id }}</span>
        <span class="mono">{{ result.inference_ms.toFixed(2) }} ms</span>
      </div>
    </div>
    <p v-else class="result-empty">选择模型后点击预测，结果与耗时来自已加载的本地模型。</p>
  </div>
</template>
