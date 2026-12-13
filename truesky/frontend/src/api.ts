import type { JobResult, JobStatus, SampleItem, TamperResult } from './types'

async function parseErrorMessage(resp: Response): Promise<string> {
  const rawText = await resp.text()
  if (rawText) {
    try {
      const data = JSON.parse(rawText)
      if (typeof data?.error === 'string' && data.error.trim()) {
        return data.error
      }
      if (typeof data?.detail === 'string' && data.detail.trim()) {
        return data.detail
      }
    } catch {
      if (rawText.trim() && rawText.trim() !== 'Internal Server Error') {
        return rawText.trim().slice(0, 240)
      }
    }
  }
  if (resp.status >= 500) {
    return 'TrueSky backend encountered an unexpected error while processing your request.'
  }
  return `Upload failed (HTTP ${resp.status}).`
}

export async function fetchSamples(): Promise<SampleItem[]> {
  const resp = await fetch('/api/samples')
  if (!resp.ok) {
    throw new Error(await parseErrorMessage(resp))
  }
  const data = await resp.json()
  return Array.isArray(data.samples) ? data.samples : []
}

export type BackgroundMethod = 'classic' | 'ai'

export async function startUploadJob(
  file: File,
  backgroundMethod: BackgroundMethod = 'classic'
): Promise<{ job_id: string; step: string }> {
  const form = new FormData()
  form.append('file', file)
  form.append('background_method', backgroundMethod)
  const resp = await fetch('/api/process', {
    method: 'POST',
    body: form,
  })
  if (!resp.ok) {
    throw new Error(await parseErrorMessage(resp))
  }
  return resp.json()
}

export async function startSampleJob(
  sampleId: string,
  backgroundMethod: BackgroundMethod = 'classic'
): Promise<{ job_id: string; step: string }> {
  const form = new FormData()
  form.append('sample_id', sampleId)
  form.append('background_method', backgroundMethod)
  const resp = await fetch('/api/process', {
    method: 'POST',
    body: form,
  })
  if (!resp.ok) {
    throw new Error(await parseErrorMessage(resp))
  }
  return resp.json()
}

export async function fetchJobStatus(jobId: string): Promise<JobStatus> {
  const resp = await fetch(`/api/status/${encodeURIComponent(jobId)}`)
  if (!resp.ok) {
    throw new Error(await parseErrorMessage(resp))
  }
  return resp.json()
}

export async function fetchJobResult(jobId: string): Promise<JobResult> {
  const resp = await fetch(`/api/result/${encodeURIComponent(jobId)}`)
  if (!resp.ok) {
    throw new Error(await parseErrorMessage(resp))
  }
  return resp.json()
}

export async function runTamperCheck(jobId: string): Promise<TamperResult> {
  const resp = await fetch(`/api/tamper/${encodeURIComponent(jobId)}`, {
    method: 'POST',
  })
  if (!resp.ok) {
    throw new Error(await parseErrorMessage(resp))
  }
  return resp.json()
}

export function getReportDownloadUrl(jobId: string): string {
  return `/api/report/${encodeURIComponent(jobId)}`
}
