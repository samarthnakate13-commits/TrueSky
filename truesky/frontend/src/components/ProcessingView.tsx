import { useEffect, useState } from 'react'
import { AlertCircle, Check, Circle, Loader2, RotateCcw } from 'lucide-react'
import type { JobStatus } from '../types'

interface ProcessingViewProps {
  filename: string
  status: JobStatus | null
  error: string | null
  onReset: () => void
}

const DEFAULT_STEPS = [
  'Loading',
  'Calibration',
  'Hot pixels',
  'Trails',
  'Background',
  'Noise',
  'Truth Check',
  'Done',
]

export function ProcessingView({
  filename,
  status,
  error,
  onReset,
}: ProcessingViewProps) {
  const steps = status?.steps?.length ? status.steps : DEFAULT_STEPS
  const activeIndex = status?.step_index ?? 0
  const effectiveError = error || status?.error
  const stepResults = status?.step_results ?? {}
  const previewUrl = status?.preview_url ?? null
  const [hasLocalStackBg, setHasLocalStackBg] = useState(false)

  useEffect(() => {
    let cancelled = false
    fetch('/bg_m51_stack.jpg', { method: 'HEAD' })
      .then((res) => {
        const ctype = res.headers.get('content-type') || ''
        if (!cancelled) setHasLocalStackBg(res.ok && ctype.startsWith('image/'))
      })
      .catch(() => {
        if (!cancelled) setHasLocalStackBg(false)
      })
    return () => {
      cancelled = true
    }
  }, [])

  return (
    <div className="fade-slide-in relative min-h-[calc(100vh-61px)] overflow-hidden bg-[#0D0B22]">
      {/* Hubble Deep Field (NASA/ESA) by default, or local untracked bg_m51_stack.jpg */}
      <div className="pointer-events-none fixed inset-0 z-0">
        <img
          src={hasLocalStackBg ? '/bg_m51_stack.jpg' : '/hubble_deep_field.png'}
          alt={
            hasLocalStackBg
              ? 'M51 40-frame stack cleaned with TrueSky'
              : 'Hubble Deep Field (NASA/ESA)'
          }
          className="h-full w-full object-cover"
        />
        <div className="absolute inset-0 bg-[#0D0B22]/70" />
      </div>

      {/* Bottom-right small real-data caption */}
      <p className="pointer-events-none fixed right-8 bottom-4 z-10 text-xs text-[#B9B4D6]">
        {hasLocalStackBg
          ? 'M51 · 40 × 60 s · Cosmothon 2026 dataset · cleaned with TrueSky'
          : 'Hubble Deep Field · Credit: NASA/ESA'}
      </p>

      {/* Full-width two-column layout with 32px side padding */}
      <div className="relative z-10 grid w-full grid-cols-1 gap-6 px-8 py-6 min-[1024px]:grid-cols-[440px_minmax(0,1fr)] min-[1024px]:items-start">
        {/* LEFT: Existing step list with real measured values next to Done */}
        <section className="rounded-2xl border border-[#2A2550] bg-[#17142E] p-6">
          <p className="text-xs font-semibold tracking-wider text-[#A99BFF] uppercase">
            Processing night-sky frame
          </p>
          <h1 className="mt-1.5 text-2xl font-extrabold text-[#F3EEE3] sm:text-3xl">
            Cleaning &amp; checking{' '}
            <span className="font-serif font-normal italic text-[#F5C518]">
              every star
            </span>
          </h1>
          <p className="mt-1.5 truncate text-xs text-[#B9B4D6]">File: {filename}</p>

          {effectiveError ? (
            <div className="mt-6 space-y-4">
              <div className="flex items-start gap-3 rounded-xl border border-red-500/40 bg-red-950/30 p-4 text-sm text-red-200">
                <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-red-400" strokeWidth={1.5} />
                <div>
                  <p className="font-semibold text-red-100">Processing failed</p>
                  <p className="mt-1">{effectiveError}</p>
                </div>
              </div>
              <button
                type="button"
                onClick={onReset}
                className="inline-flex items-center gap-2 rounded-full border border-[#2A2550] px-5 py-2.5 text-sm font-medium text-[#F3EEE3] hover:border-[#F5C518]"
              >
                <RotateCcw className="h-4 w-4" strokeWidth={1.5} />
                Back to upload
              </button>
            </div>
          ) : (
            <ol className="mt-5 space-y-2.5">
              {steps.map((stepName, idx) => {
                const isCompleted = status?.done || (activeIndex >= 0 && idx < activeIndex)
                const isCurrent = !status?.done && idx === activeIndex
                const isTruth = stepName === 'Truth Check' || stepName === 'Done'
                const activeAccent = isTruth ? 'text-[#F5C518]' : 'text-[#A99BFF]'
                const measured = isCompleted ? stepResults[stepName] : undefined

                return (
                  <li
                    key={stepName}
                    className={`flex items-center justify-between gap-3 rounded-xl border px-4 py-2.5 transition-colors duration-200 ${
                      isCurrent
                        ? 'border-[#A99BFF]/60 bg-[#0D0B22]'
                        : isCompleted
                          ? 'border-[#2A2550] bg-[#0D0B22]/70'
                          : 'border-[#2A2550]/60 bg-transparent opacity-60'
                    }`}
                  >
                    <div className="flex min-w-0 items-center gap-3">
                      {isCompleted ? (
                        <Check className="h-4 w-4 shrink-0 text-emerald-400" strokeWidth={1.5} />
                      ) : isCurrent ? (
                        <Loader2
                          className={`h-4 w-4 shrink-0 animate-spin ${activeAccent}`}
                          strokeWidth={1.5}
                        />
                      ) : (
                        <Circle className="h-4 w-4 shrink-0 text-[#B9B4D6]/40" strokeWidth={1.5} />
                      )}
                      <span
                        className={`truncate text-sm font-medium ${
                          isCurrent ? 'text-[#F3EEE3]' : 'text-[#B9B4D6]'
                        }`}
                      >
                        {stepName}
                      </span>
                    </div>

                    <div className="flex shrink-0 items-center gap-2 text-xs">
                      {measured && (
                        <span className="tabular-nums font-medium text-[#F3EEE3]">
                          {measured}
                        </span>
                      )}
                      <span className="tabular-nums text-[#B9B4D6]">
                        {isCompleted ? 'Done' : isCurrent ? 'Running' : 'Queued'}
                      </span>
                    </div>
                  </li>
                )
              })}
            </ol>
          )}
        </section>

        {/* RIGHT: Live stretched preview of the photo being processed (shown whole) */}
        <section className="flex h-[calc(100vh-140px)] flex-col overflow-hidden rounded-2xl border border-[#2A2550] bg-[#17142E]">
          <div className="flex shrink-0 items-center justify-between border-b border-[#2A2550] px-5 py-3">
            <span className="text-xs font-semibold tracking-wider text-[#B9B4D6] uppercase">
              Uploaded frame preview
            </span>
            <span className="text-xs text-[#B9B4D6]">
              {previewUrl ? 'Sky-stretched original (untouched)' : 'Preparing preview…'}
            </span>
          </div>

          <div className="flex flex-1 min-h-0 items-center justify-center bg-[#0D0B22] p-3">
            {previewUrl ? (
              <img
                src={previewUrl}
                alt={`Preview of ${filename}`}
                className="h-full w-full object-contain select-none"
              />
            ) : (
              <div className="flex flex-col items-center gap-3 text-xs text-[#B9B4D6]">
                <Loader2 className="h-5 w-5 animate-spin text-[#A99BFF]" strokeWidth={1.5} />
                <span>Reading image pixels…</span>
              </div>
            )}
          </div>
        </section>
      </div>
    </div>
  )
}
