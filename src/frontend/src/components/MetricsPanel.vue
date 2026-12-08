<script setup>
import { computed } from 'vue'

const props = defineProps({
  metrics: { type: Object, default: null },
  activeModelId: { type: String, default: '' },
})

const emit = defineEmits(['select-model'])

const rows = computed(() => props.metrics?.models ?? [])

const activeRow = computed(
  () => rows.value.find((row) => row.model_id === props.activeModelId) ?? rows.value[0] ?? null,
)

const perClass = computed(() => activeRow.value?.per_class ?? [])

function percent(value) {
  return `${(value * 100).toFixed(2)}%`
}

function millis(value) {
  return value.toFixed(2)
}

function meanMillis(value) {
  return value.toFixed(3)
}
</script>

<template>
  <section class="card">
    <header class="card-header">
      <h2 class="card-title">离线评估指标</h2>
      <span v-if="metrics" class="card-hint">
        {{ metrics.train_count }} 训练 / {{ metrics.test_count }} 测试 · 种子
        {{ metrics.random_state }}
      </span>
    </header>

    <div v-if="rows.length" class="table-wrap">
      <table class="table">
        <thead>
          <tr>
            <th>模型</th>
            <th>Accuracy</th>
            <th>macro-P</th>
            <th>macro-R</th>
            <th>macro-F1</th>
            <th>fit (ms)</th>
            <th>推理均值 (ms)</th>
          </tr>
        </thead>
        <tbody>
          <tr
            v-for="row in rows"
            :key="row.model_id"
            class="is-selectable"
            :class="{ 'is-active': row.model_id === activeRow?.model_id }"
            @click="emit('select-model', row.model_id)"
          >
            <td>{{ row.model_id }}</td>
            <td class="num">{{ percent(row.accuracy) }}</td>
            <td class="num">{{ percent(row.precision_macro) }}</td>
            <td class="num">{{ percent(row.recall_macro) }}</td>
            <td class="num"><strong>{{ percent(row.f1_macro) }}</strong></td>
            <td class="num">{{ millis(row.fit_ms) }}</td>
            <td class="num">{{ meanMillis(row.inference_mean_ms) }}</td>
          </tr>
        </tbody>
      </table>
    </div>
    <p v-else class="muted">未读取到本地指标文件。</p>

    <template v-if="activeRow">
      <h3 class="card-title" style="margin: 18px 0 8px">
        每类指标 · {{ activeRow.model_id }}
      </h3>
      <div class="table-wrap">
        <table class="table">
          <thead>
            <tr>
              <th>类别</th>
              <th>精确率</th>
              <th>召回率</th>
              <th>F1</th>
              <th>支持数</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="item in perClass" :key="item.label">
              <td class="num">{{ item.label }}</td>
              <td class="num">{{ percent(item.precision) }}</td>
              <td class="num">{{ percent(item.recall) }}</td>
              <td class="num">{{ percent(item.f1) }}</td>
              <td class="num">{{ item.support }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </template>
  </section>
</template>
