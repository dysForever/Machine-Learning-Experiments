const BASE_URL = '/api/v1'

export class ApiError extends Error {
  constructor(message, status) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

function describeDetail(body) {
  const detail = body?.detail
  if (typeof detail === 'string') return detail
  if (Array.isArray(detail)) {
    return detail
      .map((item) => {
        const field = Array.isArray(item.loc) ? item.loc.slice(1).join('.') : ''
        return field ? `${field}: ${item.msg}` : item.msg
      })
      .join('；')
  }
  return ''
}

async function request(path, options = {}) {
  let response
  try {
    response = await fetch(`${BASE_URL}${path}`, {
      headers: { 'Content-Type': 'application/json' },
      ...options,
    })
  } catch (error) {
    throw new ApiError('无法连接后端服务，请确认 FastAPI 已启动', 0)
  }
  const body = await response.json().catch(() => null)
  if (!response.ok) {
    throw new ApiError(describeDetail(body) || `请求失败（HTTP ${response.status}）`, response.status)
  }
  return body
}

export function fetchModels() {
  return request('/models')
}

export function fetchSamples() {
  return request('/samples')
}

export function fetchMetrics() {
  return request('/metrics')
}

export function predict(modelId, values) {
  return request('/predict', {
    method: 'POST',
    body: JSON.stringify({ model_id: modelId, values }),
  })
}

export function compare(values) {
  return request('/compare', {
    method: 'POST',
    body: JSON.stringify({ values }),
  })
}
