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

  return (
    <div className="fade-slide-in mx-auto max-w-2xl px-6 py-16 sm:py-24">
      <div className="rounded-2xl border border-[#2A2550] bg-[#17142E] p-6 sm:p-8">
        <p className="text-sm font-medium text-[#A99BFF]">Processing night-sky frame</p>
        <h1 className="mt-2 text-3xl font-extrabold text-[#F3EEE3]">
          Cleaning &amp; checking{' '}
          <span className="font-serif font-normal italic text-[#F5C518]">
            every star
          </span>
        </h1>
        <p className="mt-2 truncate text-sm text-[#B9B4D6]">File: {filename}</p>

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
          <ol className="mt-8 space-y-3">
            {steps.map((stepName, idx) => {
              const isCompleted = status?.done || (activeIndex >= 0 && idx < activeIndex)
              const isCurrent = !status?.done && idx === activeIndex
              const isTruth = stepName === 'Truth Check' || stepName === 'Done'
              const activeAccent = isTruth ? 'text-[#F5C518]' : 'text-[#A99BFF]'

              return (
                <li
                  key={stepName}
                  className={`flex items-center justify-between rounded-xl border px-4 py-3 transition-colors duration-200 ${
                    isCurrent
                      ? 'border-[#A99BFF]/60 bg-[#0D0B22]'
                      : isCompleted
                        ? 'border-[#2A2550] bg-[#0D0B22]/60'
                        : 'border-[#2A2550]/60 bg-transparent opacity-60'
                  }`}
                >
                  <div className="flex items-center gap-3">
                    {isCompleted ? (
                      <Check className="h-4 w-4 text-emerald-400" strokeWidth={1.5} />
                    ) : isCurrent ? (
                      <Loader2
                        className={`h-4 w-4 animate-spin ${activeAccent}`}
                        strokeWidth={1.5}
                      />
                    ) : (
                      <Circle className="h-4 w-4 text-[#B9B4D6]/40" strokeWidth={1.5} />
                    )}
                    <span
                      className={`text-sm font-medium ${
                        isCurrent ? 'text-[#F3EEE3]' : 'text-[#B9B4D6]'
                      }`}
                    >
                      {stepName}
                    </span>
                  </div>
                  <span className="tabular-nums text-xs text-[#B9B4D6]">
                    {isCompleted ? 'Done' : isCurrent ? 'Running' : 'Queued'}
                  </span>
                </li>
              )
            })}
          </ol>
        )}
      </div>
    </div>
  )
}
