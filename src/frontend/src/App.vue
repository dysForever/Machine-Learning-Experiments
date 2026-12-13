<script setup>
import { computed, onMounted, ref } from 'vue'
import { compare, fetchMetrics, fetchModels, fetchSamples, predict } from './api/client'
import ComparePanel from './components/ComparePanel.vue'
import ConfusionMatrixPanel from './components/ConfusionMatrixPanel.vue'
import MetricsPanel from './components/MetricsPanel.vue'
import PredictPanel from './components/PredictPanel.vue'
import SampleBrowser from './components/SampleBrowser.vue'
import SamplePreview from './components/SamplePreview.vue'

const models = ref([])
const samples = ref([])
const metrics = ref(null)
const selectedSample = ref(null)
const prediction = ref(null)
const predictionLoading = ref(false)
const comparison = ref(null)
const comparisonLoading = ref(false)
const activeModelId = ref('')
const loading = ref(true)
const errorMessage = ref('')
const metricsWarning = ref('')
let sampleVersion = 0

const availableCount = computed(() => models.value.filter((model) => model.available).length)
const activeMetrics = computed(
  () =>
    (metrics.value?.models ?? []).find((row) => row.model_id === activeModelId.value) ??
    metrics.value?.models?.[0] ??
    null,
)
const activeDisplayName = computed(
  () => models.value.find((model) => model.model_id === activeMetrics.value?.model_id)
    ?.display_name ?? '',
)

async function bootstrap() {
  loading.value = true
  errorMessage.value = ''
  metricsWarning.value = ''
  try {
    const [modelPayload, samplePayload] = await Promise.all([fetchModels(), fetchSamples()])
    models.value = modelPayload.models
    samples.value = samplePayload.samples
    selectSample(samples.value[0] ?? null)
    const firstAvailable = models.value.find((model) => model.available)
    activeModelId.value = firstAvailable?.model_id ?? models.value[0]?.model_id ?? ''
  } catch (error) {
    errorMessage.value = error.message
  } finally {
    loading.value = false
  }
  try {
    metrics.value = await fetchMetrics()
  } catch (error) {
    metricsWarning.value = `离线指标不可用：${error.message}`
  }
}

function selectSample(sample) {
  sampleVersion += 1
  selectedSample.value = sample
  prediction.value = null
  comparison.value = null
  predictionLoading.value = false
  comparisonLoading.value = false
}

async function runPredict({ modelId, values }) {
  const version = sampleVersion
  predictionLoading.value = true
  errorMessage.value = ''
  try {
    const result = await predict(modelId, values)
    if (version === sampleVersion) prediction.value = result
  } catch (error) {
    if (version === sampleVersion) {
      prediction.value = null
      errorMessage.value = error.message
    }
  } finally {
    if (version === sampleVersion) predictionLoading.value = false
  }
}

async function runCompare(values) {
  if (!values) return
  const version = sampleVersion
  comparisonLoading.value = true
  errorMessage.value = ''
  try {
    const result = await compare(values)
    if (version === sampleVersion) comparison.value = result
  } catch (error) {
    if (version === sampleVersion) {
      comparison.value = null
      errorMessage.value = error.message
    }
  } finally {
    if (version === sampleVersion) comparisonLoading.value = false
  }
}

onMounted(bootstrap)
</script>

<template>
  <div class="app-shell">
    <header class="topbar">
      <div>
        <h1>手写数字识别实验系统</h1>
        <p class="subtitle">
          八个监督学习模型 · 同一份 digits 数据与固定划分 · 预测、对比、指标与混淆矩阵
        </p>
      </div>
      <div class="status-row">
        <span class="badge" :class="loading ? 'badge-muted' : errorMessage ? 'badge-error' : 'badge-ok'">
          {{ loading ? '连接中' : errorMessage ? '后端异常' : '后端已连接' }}
        </span>
        <span class="badge badge-muted">模型 {{ availableCount }}/8</span>
      </div>
    </header>

    <div v-if="errorMessage" class="alert alert-error">
      <span>{{ errorMessage }}</span>
      <button type="button" class="btn" style="margin-left: auto" @click="bootstrap">
        重试
      </button>
    </div>
    <div v-if="metricsWarning" class="alert alert-info">{{ metricsWarning }}</div>

    <div class="layout">
      <SampleBrowser
        :samples="samples"
        :selected-id="selectedSample?.sample_id ?? ''"
        @select="selectSample"
      />

      <div class="stack">
        <section class="card">
          <header class="card-header">
            <h2 class="card-title">样本与单模型预测</h2>
            <span class="card-hint">原始像素 8×8，取值 0–16</span>
          </header>
          <SamplePreview :sample="selectedSample" />
          <PredictPanel
            :models="models"
            :sample="selectedSample"
            :result="prediction"
            :loading="predictionLoading"
            @predict="runPredict"
          />
        </section>

        <ComparePanel
          :models="models"
          :sample="selectedSample"
          :result="comparison"
          :loading="comparisonLoading"
          @compare="runCompare"
        />
      </div>
    </div>

    <div class="layout-secondary">
      <MetricsPanel
        :metrics="metrics"
        :active-model-id="activeMetrics?.model_id ?? ''"
        @select-model="activeModelId = $event"
      />
      <ConfusionMatrixPanel
        :matrix="activeMetrics?.confusion_matrix ?? []"
        :model-name="activeDisplayName"
      />
    </div>

    <p class="footer-note">
      样本为固定测试集（1,437 训练 / 360 测试，种子 42）；指标与混淆矩阵来自本地
      result/metrics.json，页面不重新训练。
    </p>
  </div>
</template>
