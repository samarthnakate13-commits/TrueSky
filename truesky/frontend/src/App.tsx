import { useEffect, useState } from 'react'
import {
  type BackgroundMethod,
  fetchJobResult,
  fetchJobStatus,
  fetchSamples,
  startSampleJob,
  startUploadJob,
} from './api'
import { HomeUpload } from './components/HomeUpload'
import { ProcessingView } from './components/ProcessingView'
import { ResultsView } from './components/ResultsView'
import type { JobResult, JobStatus, SampleItem } from './types'

type Screen = 'home' | 'processing' | 'results'

export default function App() {
  const [screen, setScreen] = useState<Screen>('home')
  const [samples, setSamples] = useState<SampleItem[]>([])
  const [samplesLoading, setSamplesLoading] = useState(true)
  const [samplesError, setSamplesError] = useState<string | null>(null)

  const [submitting, setSubmitting] = useState(false)
  const [submitError, setSubmitError] = useState<string | null>(null)
  const [backgroundMethod, setBackgroundMethod] = useState<BackgroundMethod>('classic')

  const [jobId, setJobId] = useState<string | null>(null)
  const [activeFilename, setActiveFilename] = useState<string>('')
  const [jobStatus, setJobStatus] = useState<JobStatus | null>(null)
  const [pollError, setPollError] = useState<string | null>(null)
  const [jobResult, setJobResult] = useState<JobResult | null>(null)

  useEffect(() => {
    let cancelled = false
    fetchSamples()
      .then((items) => {
        if (!cancelled) {
          setSamples(items)
          setSamplesError(null)
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setSamplesError(err instanceof Error ? err.message : 'Unable to reach TrueSky backend.')
        }
      })
      .finally(() => {
        if (!cancelled) setSamplesLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [])

  useEffect(() => {
    if (screen !== 'processing' || !jobId) return
    let cancelled = false
    let timerId: number | undefined

    const poll = async () => {
      try {
        const st = await fetchJobStatus(jobId)
        if (cancelled) return
        setJobStatus(st)

        if (st.error) {
          setPollError(st.error)
          return
        }
        if (st.done) {
          const res = await fetchJobResult(jobId)
          if (cancelled) return
          setJobResult(res)
          setScreen('results')
          return
        }
        timerId = window.setTimeout(poll, 450)
      } catch (err) {
        if (!cancelled) {
          setPollError(err instanceof Error ? err.message : 'Lost connection while polling.')
        }
      }
    }

    poll()
    return () => {
      cancelled = true
      if (timerId !== undefined) window.clearTimeout(timerId)
    }
  }, [screen, jobId])

  const beginJob = async (
    label: string,
    starter: () => Promise<{ job_id: string; step: string }>
  ) => {
    setSubmitting(true)
    setSubmitError(null)
    setPollError(null)
    setJobResult(null)
    setJobStatus(null)
    try {
      const started = await starter()
      setActiveFilename(label)
      setJobId(started.job_id)
      setScreen('processing')
    } catch (err) {
      setSubmitError(err instanceof Error ? err.message : 'Failed to start processing job.')
    } finally {
      setSubmitting(false)
    }
  }

  const handleReset = () => {
    setJobId(null)
    setJobStatus(null)
    setJobResult(null)
    setPollError(null)
    setSubmitError(null)
    setScreen('home')
  }

  return (
    <div className="min-h-screen bg-[#0D0B22] text-[#F3EEE3]">
      <nav className="border-b border-[#2A2550]">
        <div
          className={`flex items-center justify-between py-4 ${
            screen === 'results' ? 'px-8' : 'mx-auto max-w-6xl px-6'
          }`}
        >
          <button
            type="button"
            onClick={handleReset}
            className="text-left text-lg font-extrabold tracking-tight text-[#F3EEE3]"
          >
            True<span className="font-serif font-normal italic text-[#F5C518]">Sky</span>
          </button>
          <span className="text-xs text-[#B9B4D6]">Clean the sky. Keep it true.</span>
        </div>
      </nav>

      <main>
        {screen === 'home' && (
          <HomeUpload
            samples={samples}
            samplesLoading={samplesLoading}
            samplesError={samplesError}
            submitting={submitting}
            submitError={submitError}
            backgroundMethod={backgroundMethod}
            onBackgroundMethodChange={setBackgroundMethod}
            onUploadFile={(file) =>
              beginJob(file.name, () => startUploadJob(file, backgroundMethod))
            }
            onSelectSample={(id) => {
              const found = samples.find((s) => s.id === id)
              beginJob(found?.filename || id.toUpperCase(), () =>
                startSampleJob(id, backgroundMethod)
              )
            }}
          />
        )}

        {screen === 'processing' && (
          <ProcessingView
            filename={activeFilename}
            status={jobStatus}
            error={pollError}
            onReset={handleReset}
          />
        )}

        {screen === 'results' && jobResult && (
          <ResultsView result={jobResult} onReset={handleReset} />
        )}
      </main>
    </div>
  )
}
