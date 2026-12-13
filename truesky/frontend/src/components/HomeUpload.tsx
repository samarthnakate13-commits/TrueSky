import { useEffect, useRef, useState } from 'react'
import { AlertCircle, ArrowRight, Upload } from 'lucide-react'
import type { BackgroundMethod } from '../api'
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
  const [hasLocalLagoon, setHasLocalLagoon] = useState(false)
  const [hasLocalStrip, setHasLocalStrip] = useState(false)

  useEffect(() => {
    let cancelled = false
    const checkImage = async (url: string): Promise<boolean> => {
      try {
        const res = await fetch(url, { method: 'HEAD' })
        const ctype = res.headers.get('content-type') || ''
        return res.ok && ctype.startsWith('image/')
      } catch {
        return false
      }
    }

    checkImage('/bg_lagoon.jpg').then((ok) => {
      if (!cancelled) setHasLocalLagoon(ok)
    })
    Promise.all(PREVIEW_STRIP.map((item) => checkImage(item.src))).then((flags) => {
      if (!cancelled) setHasLocalStrip(flags.every(Boolean))
    })
    return () => {
      cancelled = true
    }
  }, [])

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
    <div className="fade-slide-in grid min-h-[calc(100vh-61px)] w-full grid-cols-1 bg-[#0D0B22] lg:grid-cols-2">
      {/* LEFT HALF: vertically centred, 64px left padding on desktop */}
      <div className="flex items-center px-6 py-8 lg:py-4 lg:pr-4 lg:pl-16">
        <div className="w-full max-w-[692px]">
          <h1 className="text-[48px] leading-[0.98] font-extrabold text-[#F3EEE3] sm:text-[64px] lg:text-[74px] xl:text-[84px]">
            Clean your{' '}
            <span className="whitespace-nowrap">night&#8209;sky</span> photo. Keep it{' '}
            <span className="font-serif font-normal italic text-[#F5C518]">true</span>.
          </h1>

          <p className="mt-3 text-[18px] leading-[1.45] text-[#B9B4D6] xl:text-[22px]">
            Removes glow, trails and grain — then shows you every star it kept, lost or changed.
          </p>

          {/* Upload card */}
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
            className={`mt-4 cursor-pointer rounded-2xl border p-5 transition-colors duration-200 xl:p-6 ${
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

            <div className="flex items-center gap-4">
              <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-xl border border-[#2A2550] bg-[#0D0B22] text-[#A99BFF]">
                <Upload className="h-5 w-5" strokeWidth={1.5} />
              </div>
              <div className="min-w-0 flex-1">
                <p className="truncate text-[20px] leading-tight font-semibold text-[#F3EEE3] xl:text-[22px]">
                  {selectedFile ? selectedFile.name : 'Drop a sky photo here, or browse'}
                </p>
                <p className="mt-1 text-sm text-[#B9B4D6]">
                  FITS, DSLR RAW, JPEG, PNG or TIFF · max 200 MB
                </p>
              </div>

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
                className="inline-flex shrink-0 items-center gap-2 rounded-full bg-[#F5C518] px-6 py-3 text-[18px] font-semibold text-[#0D0B22] transition-opacity duration-200 hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {submitting ? 'Uploading…' : selectedFile ? 'Clean photo' : 'Choose file'}
                <ArrowRight className="h-5 w-5" strokeWidth={1.5} />
              </button>
            </div>
          </div>

          {activeError && (
            <div className="mt-3 flex items-start gap-2.5 rounded-xl border border-red-500/40 bg-red-950/30 px-4 py-2.5 text-sm text-red-200">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-400" strokeWidth={1.5} />
              <span>{activeError}</span>
            </div>
          )}

          {/* Background toggle (18px) & Sample buttons (18px) */}
          <div className="mt-4 flex flex-wrap items-center gap-4">
            <span className="text-[18px] font-medium text-[#B9B4D6]">Background:</span>
            <div
              role="radiogroup"
              aria-label="Background removal method"
              className="inline-flex rounded-full border border-[#2A2550] bg-[#17142E] p-1"
            >
              <button
                type="button"
                role="radio"
                aria-checked={backgroundMethod === 'classic'}
                disabled={submitting}
                onClick={() => onBackgroundMethodChange('classic')}
                className={`rounded-full px-4 py-1.5 text-[18px] font-medium transition-colors duration-200 ${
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
                className={`rounded-full px-4 py-1.5 text-[18px] font-medium transition-colors duration-200 ${
                  backgroundMethod === 'ai'
                    ? 'bg-[#A99BFF] text-[#0D0B22]'
                    : 'text-[#B9B4D6] hover:text-[#F3EEE3]'
                }`}
              >
                AI (GraXpert)
              </button>
            </div>
          </div>

          <div className="mt-3 flex flex-wrap items-center gap-3">
            <button
              type="button"
              disabled={submitting || samplesLoading || !m51Sample?.available}
              onClick={() => onSelectSample('m51')}
              className="rounded-full border border-[#2A2550] bg-[#0D0B22] px-6 py-2.5 text-[18px] font-medium text-[#F3EEE3] transition-colors duration-200 hover:border-[#F5C518] hover:text-[#F5C518] disabled:cursor-not-allowed disabled:opacity-50"
            >
              Try M51 sample
            </button>
            <button
              type="button"
              disabled={submitting || samplesLoading || !lagoonSample?.available}
              onClick={() => onSelectSample('lagoon')}
              className="rounded-full border border-[#2A2550] bg-[#0D0B22] px-6 py-2.5 text-[18px] font-medium text-[#F3EEE3] transition-colors duration-200 hover:border-[#F5C518] hover:text-[#F5C518] disabled:cursor-not-allowed disabled:opacity-50"
            >
              Try Lagoon sample
            </button>
          </div>

          {samplesError && (
            <p className="mt-2.5 text-sm text-red-300">
              Sample service unavailable: {samplesError}
            </p>
          )}

          {/* Before / After / Truth Check thumbnail strip when optional local previews exist */}
          {hasLocalStrip && (
            <div className="mt-4 flex flex-wrap gap-3 min-[1600px]:gap-4">
              {PREVIEW_STRIP.map((item) => (
                <div
                  key={item.label}
                  className="w-[198px] overflow-hidden rounded-xl border border-[#2A2550] bg-[#17142E] min-[1560px]:w-[220px]"
                >
                  <img
                    src={item.src}
                    alt={item.label}
                    className="h-[116px] w-full object-cover min-[1600px]:h-[156px]"
                  />
                  <p className="px-3 py-1.5 text-[16px] leading-tight font-medium text-[#F3EEE3]">
                    {item.label}
                  </p>
                </div>
              ))}
            </div>
          )}

          <p className="mt-3 text-[16px] text-[#B9B4D6]">
            Your original photo is never changed.
          </p>
        </div>
      </div>

      {/* RIGHT HALF: Hubble Deep Field (NASA/ESA) by default, or local untracked bg_lagoon.jpg */}
      <div className="relative h-72 w-full lg:h-auto lg:min-h-[calc(100vh-61px)]">
        <img
          src={hasLocalLagoon ? '/bg_lagoon.jpg' : '/hubble_deep_field.png'}
          alt={
            hasLocalLagoon
              ? 'Lagoon Nebula stacked exposure cleaned with TrueSky'
              : 'Hubble Deep Field (NASA/ESA)'
          }
          className="h-full w-full object-cover"
          style={{
            objectPosition: hasLocalLagoon ? '50% 52%' : '50% 50%',
            maskImage:
              'linear-gradient(to right, transparent 0%, rgba(0, 0, 0, 0.5) 12%, black 28%, black 100%)',
            WebkitMaskImage:
              'linear-gradient(to right, transparent 0%, rgba(0, 0, 0, 0.5) 12%, black 28%, black 100%)',
          }}
        />
        <p className="absolute right-8 bottom-4 z-10 rounded-full bg-[#0D0B22]/75 px-3 py-1 text-[13px] text-[#B9B4D6]">
          {hasLocalLagoon
            ? 'Lagoon Nebula · 40 × 60 s · Cosmothon 2026 dataset · cleaned with TrueSky'
            : 'Hubble Deep Field · Credit: NASA/ESA'}
        </p>
      </div>
    </div>
  )
}
