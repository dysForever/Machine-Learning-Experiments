<script setup>
import { onBeforeUnmount, onMounted, ref, watch } from 'vue'
import * as echarts from 'echarts/core'
import { HeatmapChart } from 'echarts/charts'
import { GridComponent, TooltipComponent, VisualMapComponent } from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'

echarts.use([HeatmapChart, GridComponent, TooltipComponent, VisualMapComponent, CanvasRenderer])

const props = defineProps({
  matrix: { type: Array, default: () => [] },
  modelName: { type: String, default: '' },
})

const container = ref(null)
let chart = null
let observer = null

const labels = Array.from({ length: 10 }, (_, index) => String(index))

function buildOption() {
  const points = []
  let max = 0
  props.matrix.forEach((row, trueLabel) => {
    row.forEach((count, predicted) => {
      points.push([predicted, trueLabel, count])
      max = Math.max(max, count)
    })
  })
  return {
    tooltip: {
      position: 'top',
      formatter: (item) =>
        `真实 ${item.value[1]} → 预测 ${item.value[0]}<br/>样本数 ${item.value[2]}`,
    },
    grid: { left: 48, right: 64, top: 24, bottom: 46 },
    xAxis: {
      type: 'category',
      data: labels,
      name: '预测',
      nameLocation: 'middle',
      nameGap: 30,
      axisLabel: { fontSize: 11 },
      splitArea: { show: true },
    },
    yAxis: {
      type: 'category',
      data: labels,
      name: '真实',
      inverse: true,
      nameGap: 20,
      axisLabel: { fontSize: 11 },
      splitArea: { show: true },
    },
    visualMap: {
      min: 0,
      max: Math.max(max, 1),
      calculable: true,
      orient: 'vertical',
      right: 6,
      top: 'middle',
      itemWidth: 10,
      itemHeight: 90,
      inRange: { color: ['#eef2ff', '#a5b4fc', '#4f46e5'] },
    },
    series: [
      {
        type: 'heatmap',
        data: points,
        label: { show: true, fontSize: 10, color: '#1f2430' },
        emphasis: { itemStyle: { shadowBlur: 6, shadowColor: 'rgba(0,0,0,0.25)' } },
      },
    ],
  }
}

function render() {
  if (!chart) return
  chart.setOption(buildOption(), true)
}

onMounted(() => {
  chart = echarts.init(container.value)
  render()
  observer = new ResizeObserver(() => chart && chart.resize())
  observer.observe(container.value)
})

watch(() => props.matrix, render, { deep: true })

onBeforeUnmount(() => {
  observer?.disconnect()
  chart?.dispose()
  chart = null
})
</script>

<template>
  <section class="card">
    <header class="card-header">
      <h2 class="card-title">混淆矩阵</h2>
      <span class="card-hint">{{ modelName || '未选择模型' }} · 行真实 / 列预测</span>
    </header>
    <div ref="container" class="chart" />
  </section>
</template>
