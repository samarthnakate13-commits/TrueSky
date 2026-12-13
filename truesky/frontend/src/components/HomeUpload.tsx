import { useRef, useState } from 'react'
import { AlertCircle, ArrowRight, Upload } from 'lucide-react'
import type { BackgroundMethod } from '../api'
import { VantaRings } from './VantaRings'
import type { SampleItem } from '../types'

interface HomeUploadProps {
  samples: SampleItem[]
  samplesLoading: boolean
  samplesError: string | null
  submitting: boolean
  submitError: string | null
  backgroundMethod: BackgroundMethod
  onBackgroundMethodChange: (method: BackgroundMethod) => void
  onUploadFile: (file: File) => void
  onSelectSample: (sampleId: string) => void
}

const ACCEPTED_EXTENSIONS = '.fits,.fit,.fts,.cr2,.cr3,.nef,.arw,.dng,.jpg,.jpeg,.png,.tif,.tiff'

const PREVIEW_STRIP = [
  { src: '/18_before.jpg', label: 'Before' },
  { src: '/18_after.jpg', label: 'After' },
  { src: '/18_truthcheck.jpg', label: 'Truth Check' },
] as const

export function HomeUpload({
  samples,
  samplesLoading,
  samplesError,
  submitting,
  submitError,
  backgroundMethod,
  onBackgroundMethodChange,
  onUploadFile,
  onSelectSample,
}: HomeUploadProps) {
  const inputRef = useRef<HTMLInputElement | null>(null)
  const [dragging, setDragging] = useState(false)
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [localError, setLocalError] = useState<string | null>(null)

  const handleFilePicked = (file: File | undefined) => {
    setLocalError(null)
    if (!file) return
    if (file.size === 0) {
      setLocalError('Selected file is empty.')
      return
    }
    if (file.size > 200 * 1024 * 1024) {
      setLocalError('File exceeds the 200 MB upload limit.')
      return
    }
    setSelectedFile(file)
  }

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault()
    setDragging(false)
    const file = e.dataTransfer.files?.[0]
    if (file) {
      handleFilePicked(file)
      onUploadFile(file)
    }
  }

  const m51Sample = samples.find((s) => s.id === 'm51')
  const lagoonSample = samples.find((s) => s.id === 'lagoon')
  const activeError = localError || submitError

  return (
    <div className="fade-slide-in relative min-h-[calc(100vh-61px)] overflow-hidden bg-[#0D0B22]">
      {/* Right ~56% real M33 telescope background photo with continuous smooth fade (no seam) */}
      <div className="pointer-events-none relative h-48 w-full md:absolute md:top-0 md:right-0 md:bottom-0 md:h-full md:w-[56%]">
        <img
          src="/bg_m33.jpg"
          alt="M33 stacked telescope exposure cleaned with TrueSky"
          className="h-full w-full object-cover opacity-85"
          style={{
            objectPosition: '50% 48%',
            maskImage:
              'linear-gradient(to right, transparent 0%, rgba(0, 0, 0, 0.25) 22%, rgba(0, 0, 0, 0.78) 48%, black 70%, black 100%)',
            WebkitMaskImage:
              'linear-gradient(to right, transparent 0%, rgba(0, 0, 0, 0.25) 22%, rgba(0, 0, 0, 0.78) 48%, black 70%, black 100%)',
          }}
        />
        <p className="absolute bottom-4 left-12 z-20 text-xs text-[#B9B4D6]">
          M33 · 40 × 60 s · Cosmothon 2026 dataset · cleaned with TrueSky
        </p>
      </div>

      {/* Main left-aligned editorial column (higher up so everything fits cleanly on 1440x900) */}
      <div className="relative z-10 mx-auto flex min-h-[calc(100vh-61px)] max-w-6xl items-start px-6 pt-5 pb-12 md:pt-7">
        <div className="w-full md:w-[46%] md:pr-6">
          <h1 className="text-[38px] leading-[1.06] font-extrabold text-[#F3EEE3] sm:text-[46px] xl:text-[52px]">
            <span className="whitespace-nowrap">Clean your night&#8209;sky photo.</span>
            <br />
            Keep it{' '}
            <span className="font-serif font-normal italic text-[#F5C518]">true</span>.
          </h1>

          <p className="mt-3 text-[16px] leading-[1.55] text-[#B9B4D6]">
            Removes glow, trails and grain — then shows you every star it kept, lost or changed.
          </p>

          {/* Upload box (flat card, thin 1px #2A2550 border) */}
          <div
            role="button"
            tabIndex={0}
            onClick={() => !submitting && inputRef.current?.click()}
            onKeyDown={(e) => {
              if ((e.key === 'Enter' || e.key === ' ') && !submitting) {
                e.preventDefault()
                inputRef.current?.click()
              }
            }}
            onDragOver={(e) => {
              e.preventDefault()
              setDragging(true)
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={handleDrop}
            className={`mt-5 cursor-pointer rounded-2xl border p-5 transition-colors duration-200 ${
              dragging
                ? 'border-[#A99BFF] bg-[#17142E]'
                : 'border-[#2A2550] bg-[#17142E] hover:border-[#A99BFF]/70'
            }`}
          >
            <input
              ref={inputRef}
              type="file"
              accept={ACCEPTED_EXTENSIONS}
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0]
                handleFilePicked(f)
                if (f) onUploadFile(f)
              }}
            />

            <div className="flex items-start gap-3.5">
              <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-[#2A2550] bg-[#0D0B22] text-[#A99BFF]">
                <Upload className="h-4 w-4" strokeWidth={1.5} />
              </div>
              <div className="min-w-0 flex-1">
                <p className="truncate text-base font-semibold text-[#F3EEE3]">
                  {selectedFile ? selectedFile.name : 'Drop a sky photo here, or browse'}
                </p>
                <p className="mt-0.5 text-xs text-[#B9B4D6]">
                  FITS, DSLR RAW, JPEG, PNG or TIFF · max 200 MB
                </p>
              </div>
            </div>

            <div className="mt-4 flex flex-wrap items-center gap-3">
              <button
                type="button"
                disabled={submitting}
                onClick={(e) => {
                  e.stopPropagation()
                  if (selectedFile) {
                    onUploadFile(selectedFile)
                  } else {
                    inputRef.current?.click()
                  }
                }}
                className="inline-flex items-center gap-2 rounded-full bg-[#F5C518] px-5 py-2 text-sm font-semibold text-[#0D0B22] transition-opacity duration-200 hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {submitting ? 'Uploading…' : selectedFile ? 'Clean photo' : 'Choose file'}
                <ArrowRight className="h-4 w-4" strokeWidth={1.5} />
              </button>
            </div>
          </div>

          {activeError && (
            <div className="mt-3 flex items-start gap-2.5 rounded-xl border border-red-500/40 bg-red-950/30 px-4 py-2.5 text-sm text-red-200">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-400" strokeWidth={1.5} />
              <span>{activeError}</span>
            </div>
          )}

          {/* Background method choice: Classic / AI (GraXpert) */}
          <div className="mt-4 flex flex-wrap items-center gap-3">
            <span className="text-xs font-medium text-[#B9B4D6]">Background:</span>
            <div
              role="radiogroup"
              aria-label="Background removal method"
              className="inline-flex rounded-full border border-[#2A2550] bg-[#17142E] p-0.5"
            >
              <button
                type="button"
                role="radio"
                aria-checked={backgroundMethod === 'classic'}
                disabled={submitting}
                onClick={() => onBackgroundMethodChange('classic')}
                className={`rounded-full px-3.5 py-1 text-xs font-medium transition-colors duration-200 ${
                  backgroundMethod === 'classic'
                    ? 'bg-[#A99BFF] text-[#0D0B22]'
                    : 'text-[#B9B4D6] hover:text-[#F3EEE3]'
                }`}
              >
                Classic
              </button>
              <button
                type="button"
                role="radio"
                aria-checked={backgroundMethod === 'ai'}
                disabled={submitting}
                onClick={() => onBackgroundMethodChange('ai')}
                className={`rounded-full px-3.5 py-1 text-xs font-medium transition-colors duration-200 ${
                  backgroundMethod === 'ai'
                    ? 'bg-[#A99BFF] text-[#0D0B22]'
                    : 'text-[#B9B4D6] hover:text-[#F3EEE3]'
                }`}
              >
                AI (GraXpert)
              </button>
            </div>
          </div>

          {/* Sample outline pill buttons */}
          <div className="mt-4 flex flex-wrap items-center gap-3">
            <button
              type="button"
              disabled={submitting || samplesLoading || !m51Sample?.available}
              onClick={() => onSelectSample('m51')}
              className="rounded-full border border-[#2A2550] bg-[#0D0B22] px-5 py-2 text-sm font-medium text-[#F3EEE3] transition-colors duration-200 hover:border-[#F5C518] hover:text-[#F5C518] disabled:cursor-not-allowed disabled:opacity-50"
            >
              Try M51 sample
            </button>
            <button
              type="button"
              disabled={submitting || samplesLoading || !lagoonSample?.available}
              onClick={() => onSelectSample('lagoon')}
              className="rounded-full border border-[#2A2550] bg-[#0D0B22] px-5 py-2 text-sm font-medium text-[#F3EEE3] transition-colors duration-200 hover:border-[#F5C518] hover:text-[#F5C518] disabled:cursor-not-allowed disabled:opacity-50"
            >
              Try Lagoon sample
            </button>
          </div>

          {samplesError && (
            <p className="mt-2.5 text-xs text-red-300">
              Sample service unavailable: {samplesError}
            </p>
          )}

          {/* Strip of three real thumbnails under the sample buttons */}
          <div className="mt-5 grid grid-cols-3 gap-3">
            {PREVIEW_STRIP.map((item) => (
              <div
                key={item.label}
                className="overflow-hidden rounded-xl border border-[#2A2550] bg-[#17142E]"
              >
                <img
                  src={item.src}
                  alt={item.label}
                  className="aspect-square w-full object-cover"
                />
                <p className="px-2.5 py-1.5 text-[14px] leading-tight font-medium text-[#F3EEE3]">
                  {item.label}
                </p>
              </div>
            ))}
          </div>

          <p className="mt-3 text-xs text-[#B9B4D6]">
            Your original photo is never changed.
          </p>
        </div>
      </div>

      {/* Subtle Vanta RINGS bottom-right (Home page only, unmounted on Processing/Results) */}
      <VantaRings />
    </div>
  )
}
