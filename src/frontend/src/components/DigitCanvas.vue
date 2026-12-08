<script setup>
import { onMounted, ref, watch } from 'vue'

const props = defineProps({
  values: { type: Array, required: true },
  size: { type: Number, default: 40 },
})

const canvas = ref(null)

function paint() {
  const target = canvas.value
  if (!target || !props.values?.length) return
  const source = document.createElement('canvas')
  source.width = 8
  source.height = 8
  const sourceContext = source.getContext('2d')
  const image = sourceContext.createImageData(8, 8)
  props.values.forEach((raw, index) => {
    // digits 中 0 是白纸、16 是墨迹；绘制时反相，得到白底黑字的正常观感。
    const tone = Math.max(0, Math.min(255, 255 - Math.round((raw / 16) * 255)))
    const offset = index * 4
    image.data[offset] = tone
    image.data[offset + 1] = tone
    image.data[offset + 2] = tone
    image.data[offset + 3] = 255
  })
  sourceContext.putImageData(image, 0, 0)
  target.width = props.size
  target.height = props.size
  const context = target.getContext('2d')
  context.imageSmoothingEnabled = false
  context.clearRect(0, 0, props.size, props.size)
  context.drawImage(source, 0, 0, props.size, props.size)
}

onMounted(paint)
watch(() => [props.values, props.size], paint)
</script>

<template>
  <canvas ref="canvas" class="digit" :style="{ width: `${size}px`, height: `${size}px` }" />
</template>
