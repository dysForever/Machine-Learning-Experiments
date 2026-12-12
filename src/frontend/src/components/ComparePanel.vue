<script setup>
import { computed } from 'vue'

const props = defineProps({
  models: { type: Array, default: () => [] },
  sample: { type: Object, default: null },
  result: { type: Object, default: null },
  loading: { type: Boolean, default: false },
})

const emit = defineEmits(['compare'])

const nameById = computed(() => {
  const mapping = new Map()
  props.models.forEach((model) => mapping.set(model.model_id, model.display_name))
  return mapping
})

const agreeBadge = computed(() => {
  if (!props.result) return null
  if (props.result.agree === true) return { text: '八个模型结果一致', className: 'badge-ok' }
  if (props.result.agree === false) return { text: '模型之间存在分歧', className: 'badge-warn' }
  return { text: '部分模型不可用，无法判断一致', className: 'badge-muted' }
})

function isWrong(item) {
  return item.predicted_label !== null && item.predicted_label !== props.sample?.true_label
}
</script>

<template>
  <section class="card">
    <header class="card-header">
      <h2 class="card-title">八模型对比</h2>
      <button
        type="button"
        class="btn btn-primary"
        :disabled="!sample || loading"
        @click="emit('compare', sample?.values)"
      >
        {{ loading ? '对比中…' : '运行全部模型' }}
      </button>
    </header>
    <div v-if="agreeBadge" class="row" style="margin-bottom: 10px">
      <span class="badge" :class="agreeBadge.className">{{ agreeBadge.text }}</span>
      <span v-if="sample" class="card-hint">真实标签 {{ sample.true_label }}</span>
    </div>
    <div v-if="result" class="table-wrap">
      <table class="table">
        <thead>
          <tr>
            <th>模型</th>
            <th>预测</th>
            <th>耗时</th>
            <th>状态</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="item in result.results" :key="item.model_id">
            <td>{{ nameById.get(item.model_id) ?? item.model_id }}</td>
            <td class="num">
              <strong :class="{ 'text-warn': isWrong(item) }">
                {{ item.predicted_label ?? '—' }}
              </strong>
            </td>
            <td class="num">
              {{ item.inference_ms === null ? '—' : `${item.inference_ms.toFixed(2)} ms` }}
            </td>
            <td>
              <span v-if="item.error" class="badge badge-error">{{ item.error }}</span>
              <span v-else-if="isWrong(item)" class="badge badge-warn">误判</span>
              <span v-else class="badge badge-ok">正确</span>
            </td>
          </tr>
        </tbody>
      </table>
    </div>
    <p v-else class="muted">用同一份像素运行全部八个模型，观察预测是否一致。</p>
  </section>
</template>
