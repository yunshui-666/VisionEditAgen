import type { Configuration } from './types'

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, { ...init, cache: 'no-store', credentials: 'same-origin' })
  if (!response.ok) {
    const data = await response.json().catch(() => null)
    const detail = data?.detail
    const message = typeof detail === 'string' ? detail
      : Array.isArray(detail) ? '输入参数不符合要求，请检查后重试。'
      : `请求失败（HTTP ${response.status}）`
    throw new Error(message)
  }
  return response.json() as Promise<T>
}

export function post<T>(path: string, data?: unknown) {
  return api<T>(path, {
    method: 'POST',
    ...(data === undefined ? {} : { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) }),
  })
}

let configuration: Promise<Configuration> | undefined
export function openSession() {
  configuration ??= post<Configuration>('/api/session').catch((error: unknown) => {
    configuration = undefined
    throw error
  })
  return configuration
}
