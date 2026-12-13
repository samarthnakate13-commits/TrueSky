import { useEffect, useRef, useState } from 'react'
import { ReactCompareSlider, ReactCompareSliderImage } from 'react-compare-slider'
import {
  AlertCircle,
  AlertTriangle,
  Crosshair,
  Download,
  Info,
  Minus,
  RotateCcw,
  ShieldCheck,
  SlidersHorizontal,
  Sun,
  Waves,
} from 'lucide-react'
import { getReportDownloadUrl, runTamperCheck } from '../api'
import type { ExplanationCard, JobResult, TamperResult } from '../types'

interface ResultsViewProps {
  result: JobResult
  onReset: () => void
}

type ViewerTab = 'normal' | 'changemap' | 'staraudit' | 'removed' | 'background_model'

const VIEW_TABS: { id: ViewerTab; label: string }[] = [
  { id: 'normal', label: 'Normal' },
  { id: 'changemap', label: 'Change map' },
  { id: 'staraudit', label: 'Star audit' },
  { id: 'removed', label: 'What we removed' },
  { id: 'background_model', label: 'Background model' },
]

function buildShortTitle(result: JobResult): string {
  const raw = result.filename
  const base = raw.replace(/\.[^/.]+$/, '')
  const known = [
    ['m51', 'M51'],
    ['m31', 'M31'],
    ['m33', 'M33'],
    ['m13', 'M13'],
    ['lagoon', 'Lagoon'],
    ['hubble', 'Hubble Deep Field'],
  ] as const

  const low = base.toLowerCase()
  let subject: string | undefined = known.find(([needle]) => low.includes(needle))?.[1]
  if (!subject) {
    // Strip leading date/exposure stamps if present, else use clean stem
    const cleaned = base
      .replace(/^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_+/, '')
      .replace(/^[+-]?\d+(\.\d+)?_\d+(\.\d+)?s_*/, '')
      .replace(/[_-]+/g, ' ')
      .trim()
    subject = cleaned || base
  }

  const kind = low.includes('stack') ? 'stacked' : 'single photo'
  const method =
    result.cleaning.background_method === 'graxpert'
      ? 'AI background'
      : result.cleaning.background_method === 'classic_fallback'
        ? 'classic fallback'
        : 'classic background'

  return `${subject} · ${kind} · ${method}`
}

function CardIcon({ name }: { name: string }) {
  const cls = 'h-4 w-4 shrink-0'
  switch (name) {
    case 'sliders':
      return <SlidersHorizontal className={cls} strokeWidth={1.5} />
    case 'sun':
      return <Sun className={cls} strokeWidth={1.5} />
    case 'minus':
      return <Minus className={cls} strokeWidth={1.5} />
    case 'crosshair':
      return <Crosshair className={cls} strokeWidth={1.5} />
    case 'waves':
      return <Waves className={cls} strokeWidth={1.5} />
    case 'shield-check':
      return <ShieldCheck className={cls} strokeWidth={1.5} />
    case 'alert-triangle':
      return <AlertTriangle className={cls} strokeWidth={1.5} />
    default:
      return <Info className={cls} strokeWidth={1.5} />
  }
}

function colorToken(color: string): { dot: string; iconText: string } {
  switch (color) {
    case 'blue':
      return { dot: 'bg-[#408CFF]', iconText: 'text-[#408CFF]' }
    case 'yellow':
      return { dot: 'bg-[#FAD228]', iconText: 'text-[#FAD228]' }
    case 'magenta':
      return { dot: 'bg-[#F03CDC]', iconText: 'text-[#F03CDC]' }
    case 'green':
      return { dot: 'bg-[#3CD782]', iconText: 'text-[#3CD782]' }
    case 'gold':
      return { dot: 'bg-[#F5C518]', iconText: 'text-[#F5C518]' }
    case 'orange':
      return { dot: 'bg-amber-400', iconText: 'text-amber-400' }
    case 'red':
      return { dot: 'bg-red-500', iconText: 'text-red-400' }
    default:
      return { dot: 'bg-[#A99BFF]', iconText: 'text-[#A99BFF]' }
  }
}

function getScoreStyle(score: number, hasExtendedWarning: boolean) {
  if (score < 90) {
    return {
      scoreText: 'text-red-400',
      badge: 'border-red-500/40 bg-red-950/40 text-red-200',
    }
  }
  if (hasExtendedWarning || score < 98) {
    return {
      scoreText: 'text-amber-400',
      badge: 'border-amber-400/40 bg-amber-950/30 text-amber-200',
    }
  }
  return {
    scoreText: 'text-[#F5C518]',
    badge: 'border-[#F5C518]/40 bg-[#F5C518]/10 text-[#F5C518]',
  }
}

export function ResultsView({ result, onReset }: ResultsViewProps) {
  const [activeTab, setActiveTab] = useState<ViewerTab>('normal')
  const [showFormula, setShowFormula] = useState(false)
  const [showExtendedOverlay, setShowExtendedOverlay] = useState(true)
  const [tamperLoading, setTamperLoading] = useState(false)
  const [tamperError, setTamperError] = useState<string | null>(null)
  const [tamperResult, setTamperResult] = useState<TamperResult | null>(null)

  const stageRef = useRef<HTMLDivElement | null>(null)
  const [stageBox, setStageBox] = useState<{ w: number; h: number } | null>(null)

  const s2 = result.stage2_truth_check
  const s1 = result.stage1_calibration_audit
  const cal = result.calibration
  const cl = result.cleaning
  const hasExtended = s2.extended_signal_count > 0 && s2.extended_signal_regions.length > 0
  const scoreStyle = getScoreStyle(s2.score.score, hasExtended)
  const shortTitle = buildShortTitle(result)

  useEffect(() => {
    const el = stageRef.current
    if (!el) return

    const updateSize = () => {
      const rect = el.getBoundingClientRect()
      if (rect.width <= 0 || rect.height <= 0) return
      const scale = Math.min(rect.width / result.width, rect.height / result.height)
      setStageBox({
        w: Math.max(1, Math.floor(result.width * scale)),
        h: Math.max(1, Math.floor(result.height * scale)),
      })
    }

    updateSize()
    const observer = new ResizeObserver(updateSize)
    observer.observe(el)
    window.addEventListener('resize', updateSize)
    return () => {
      observer.disconnect()
      window.removeEventListener('resize', updateSize)
    }
  }, [result.width, result.height, activeTab])

  const handleTamperClick = async () => {
    setTamperLoading(true)
    setTamperError(null)
    try {
      const res = await runTamperCheck(result.job_id)
      setTamperResult(res)
    } catch (err) {
      setTamperError(err instanceof Error ? err.message : 'Tamper test failed.')
    } finally {
      setTamperLoading(false)
    }
  }

  const singleImageUrl =
    activeTab === 'changemap'
      ? result.images.changemap
      : activeTab === 'staraudit'
        ? result.images.staraudit
        : activeTab === 'removed'
          ? result.images.removed
          : result.images.background_model

  return (
    <div className="fade-slide-in w-full px-8 py-4">
      {/* Compact dashboard header */}
      <header className="flex flex-col gap-3 border-b border-[#2A2550] pb-4 sm:flex-row sm:items-center sm:justify-between">
        <div className="min-w-0">
          <h1 className="truncate text-2xl font-extrabold text-[#F3EEE3] sm:text-3xl">
            {shortTitle}
          </h1>
          <p className="mt-0.5 truncate text-xs text-[#B9B4D6]">
            {result.filename} ·{' '}
            <span className="tabular-nums">
              {result.width}×{result.height}
            </span>{' '}
            · {result.file_format} ·{' '}
            <span className="tabular-nums">{result.elapsed_seconds.toFixed(2)}s</span> · Your
            original photo was not modified.
          </p>
        </div>

        <button
          type="button"
          onClick={onReset}
          className="inline-flex shrink-0 items-center gap-2 self-start rounded-full border border-[#2A2550] bg-[#17142E] px-5 py-2 text-sm font-medium text-[#F3EEE3] transition-colors duration-200 hover:border-[#F5C518] hover:text-[#F5C518] sm:self-auto"
        >
          <RotateCcw className="h-4 w-4" strokeWidth={1.5} />
          New photo
        </button>
      </header>

      {/* Two-column full-width dashboard (>=1100px: 420px left scroll + sticky right viewer; <1100px: image first, then cards) */}
      <div className="mt-5 grid grid-cols-1 gap-6 min-[1100px]:grid-cols-[420px_minmax(0,1fr)] min-[1100px]:items-start">
        {/* LEFT COLUMN (420px, own scroll on desktop; second on <1100px) */}
        <div className="order-2 min-w-0 space-y-5 min-[1100px]:order-1 min-[1100px]:max-h-[calc(100vh-160px)] min-[1100px]:overflow-y-auto min-[1100px]:pr-2">
          {/* 1. Truth Score hero card */}
          <section className="rounded-2xl border border-[#2A2550] bg-[#17142E] p-6">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <p className="text-xs font-semibold tracking-wider text-[#F5C518] uppercase">
                  Stage 2 · Truth Check
                </p>
                <div className="mt-1.5 flex flex-wrap items-baseline gap-3">
                  <span className={`tabular-nums text-5xl font-extrabold ${scoreStyle.scoreText}`}>
                    {s2.score.score.toFixed(1)}
                  </span>
                  <span
                    className={`inline-flex items-center rounded-full border px-3 py-0.5 text-xs font-semibold ${scoreStyle.badge}`}
                  >
                    {s2.score.label}
                  </span>
                </div>
              </div>

              <button
                type="button"
                onMouseEnter={() => setShowFormula(true)}
                onMouseLeave={() => setShowFormula(false)}
                onClick={() => setShowFormula((v) => !v)}
                title={s2.score.formula_text}
                className="inline-flex items-center gap-1.5 rounded-full border border-[#2A2550] bg-[#0D0B22] px-3 py-1 text-xs text-[#B9B4D6] hover:border-[#F5C518]"
              >
                <Info className="h-3.5 w-3.5 text-[#F5C518]" strokeWidth={1.5} />
                Formula
              </button>
            </div>

            {showFormula && (
              <div className="mt-3 rounded-xl border border-[#2A2550] bg-[#0D0B22] px-3.5 py-2 text-xs text-[#B9B4D6]">
                <span className="font-medium text-[#F3EEE3]">Formula: </span>
                <span className="tabular-nums">{s2.score.formula_text}</span>
              </div>
            )}

            <p className="mt-4 text-sm font-medium text-[#F3EEE3]">
              Stars: <span className="tabular-nums">{s2.before_total}</span> before →{' '}
              <span className="tabular-nums">{s2.after_total}</span> after ·{' '}
              <span className="tabular-nums text-amber-300">{s2.invented_count}</span> invented ·{' '}
              <span className="tabular-nums text-red-400">{s2.removed_count}</span> lost
            </p>

            <div className="mt-3 flex flex-wrap gap-x-4 gap-y-1.5 text-xs text-[#B9B4D6]">
              <span>
                Kept: <strong className="tabular-nums text-emerald-400">{s2.kept_count}</strong>
              </span>
              <span>
                Changed (&gt;50%):{' '}
                <strong className="tabular-nums text-amber-300">
                  {s2.brightness_changed_count}
                </strong>
              </span>
              <span>
                Flux shift:{' '}
                <strong className="tabular-nums text-[#F3EEE3]">
                  {s2.median_flux_change_pct.toFixed(2)}%
                </strong>
              </span>
              <span>
                In removed:{' '}
                <strong className="tabular-nums text-[#F3EEE3]">{s2.residual_star_count}</strong>
              </span>
              {s2.under_trail_count > 0 && (
                <span>
                  Under trail:{' '}
                  <strong className="tabular-nums text-[#FAD228]">{s2.under_trail_count}</strong>
                </span>
              )}
              {s2.excused_hot_pixels_count > 0 && (
                <span>
                  Hot px excused:{' '}
                  <strong className="tabular-nums text-[#F03CDC]">
                    {s2.excused_hot_pixels_count}
                  </strong>
                </span>
              )}
            </div>
          </section>

          {/* 2. Flagged-areas warning (when extended signal regions exist) */}
          {hasExtended && (
            <section className="rounded-2xl border border-amber-500/40 bg-amber-950/30 p-5 text-sm">
              <div className="flex items-start gap-2.5">
                <AlertTriangle
                  className="mt-0.5 h-4 w-4 shrink-0 text-amber-400"
                  strokeWidth={1.5}
                />
                <div>
                  <p className="font-semibold text-amber-300">
                    Extended removed signal detected — check flagged areas
                  </p>
                  <p className="mt-1 text-xs text-amber-100/90">
                    Faint nebula or galaxy glow may have been reduced here:
                  </p>
                  <ul className="mt-2 space-y-1 text-xs text-amber-200">
                    {s2.extended_signal_regions.map((reg, idx) => (
                      <li key={idx} className="tabular-nums">
                        Center ({Math.round(reg.x)}, {Math.round(reg.y)}) px · Area{' '}
                        {reg.area_px.toLocaleString()} px² · Peak {reg.peak_sigma.toFixed(2)}σ
                      </li>
                    ))}
                  </ul>
                </div>
              </div>
            </section>
          )}

          {/* 3. Stage 1 Calibration card */}
          <aside className="rounded-2xl border border-[#2A2550] bg-[#17142E] p-6">
            <p className="text-xs font-semibold tracking-wider text-[#A99BFF] uppercase">
              Stage 1 · Calibration
            </p>
            <h2 className="mt-1 font-serif text-xl font-normal text-[#F3EEE3]">
              Calibration checked separately
            </h2>
            <p className="mt-1.5 text-xs text-[#B9B4D6]">{cal.status_label}</p>

            {cal.applied && s1 ? (
              <dl className="mt-4 grid grid-cols-2 gap-3 border-t border-[#2A2550] pt-3.5 text-sm">
                <div>
                  <dt className="text-xs text-[#B9B4D6]">Raw → Cal kept</dt>
                  <dd className="tabular-nums mt-0.5 font-semibold text-emerald-400">
                    {s1.kept_count}
                  </dd>
                </div>
                <div>
                  <dt className="text-xs text-[#B9B4D6]">Median flux shift</dt>
                  <dd className="tabular-nums mt-0.5 font-semibold text-[#F3EEE3]">
                    {s1.median_flux_change_pct.toFixed(2)}%
                  </dd>
                </div>
                <div>
                  <dt className="text-xs text-[#B9B4D6]">Removed / Invented</dt>
                  <dd className="tabular-nums mt-0.5 font-semibold text-[#F3EEE3]">
                    {s1.removed_count} / {s1.invented_count}
                  </dd>
                </div>
                <div>
                  <dt className="text-xs text-[#B9B4D6]">Vignetting fixed</dt>
                  <dd className="tabular-nums mt-0.5 font-semibold text-[#A99BFF]">
                    {(cal.vignetting_pct ?? 0).toFixed(1)}%
                  </dd>
                </div>
                <div className="col-span-2 flex items-center justify-between border-t border-[#2A2550]/60 pt-2.5">
                  <dt className="text-xs text-[#B9B4D6]">Hot pixels removed — not stars</dt>
                  <dd className="tabular-nums font-semibold text-[#F3EEE3]">
                    {s1.excused_hot_pixels_count}
                  </dd>
                </div>
              </dl>
            ) : (
              <p className="mt-3 rounded-xl border border-[#2A2550] bg-[#0D0B22] p-3 text-xs text-[#B9B4D6]">
                Stage 2 Truth Check ran directly against your uploaded frame without bias/dark/flat
                subtraction.
              </p>
            )}

            <p className="mt-3 text-xs text-[#B9B4D6]">
              {cal.applied && cal.dark_exptime_s != null && cal.light_exptime_s != null
                ? `Dark ${cal.dark_exptime_s}s matched light ${cal.light_exptime_s}s`
                : 'Calibration never faked when masters are absent.'}
            </p>
          </aside>

          {/* 4. What we changed and why */}
          <section className="space-y-3">
            <div className="px-1">
              <h2 className="font-serif text-2xl font-normal text-[#F3EEE3]">
                What we changed and why
              </h2>
              <p className="mt-0.5 text-xs text-[#B9B4D6]">
                Generated directly from measurements of this photo.
              </p>
            </div>

            {result.explanations.map((card: ExplanationCard) => {
              const tok = colorToken(card.color)
              return (
                <article
                  key={card.id}
                  className="rounded-2xl border border-[#2A2550] bg-[#17142E] p-5"
                >
                  <div className="flex items-center gap-2.5">
                    <span className={`h-2.5 w-2.5 rounded-full ${tok.dot}`} />
                    <span className={tok.iconText}>
                      <CardIcon name={card.icon} />
                    </span>
                    <h3 className="font-serif text-lg font-normal text-[#F3EEE3]">
                      {card.title}
                    </h3>
                  </div>

                  <div className="mt-2.5 space-y-1.5 text-sm leading-relaxed text-[#F3EEE3]/90">
                    {card.sentences.map((s, i) => (
                      <p key={i}>{s}</p>
                    ))}
                  </div>

                  {card.details.length > 0 && (
                    <ul className="mt-3 space-y-1 border-t border-[#2A2550] pt-2.5 text-xs text-[#B9B4D6]">
                      {card.details.map((d, i) => (
                        <li key={i} className="tabular-nums">
                          {d}
                        </li>
                      ))}
                    </ul>
                  )}
                </article>
              )
            })}
          </section>

          {/* 5. Actions: Test the Truth Check & Download report */}
          <section className="rounded-2xl border border-[#2A2550] bg-[#17142E] p-5">
            <h2 className="font-serif text-xl font-normal text-[#F3EEE3]">
              Verify the verifier &amp; export
            </h2>
            <p className="mt-1 text-xs text-[#B9B4D6]">
              Inject 5 synthetic stars and dim 5 real stars by 80% on your cleaned frame to test
              Truth Check sensitivity.
            </p>

            <div className="mt-4 flex flex-col gap-2.5">
              <button
                type="button"
                disabled={tamperLoading}
                onClick={handleTamperClick}
                className="inline-flex w-full items-center justify-center gap-2 rounded-full border border-[#2A2550] bg-[#0D0B22] px-5 py-2.5 text-sm font-medium text-[#F3EEE3] transition-colors duration-200 hover:border-[#F5C518] hover:text-[#F5C518] disabled:opacity-50"
              >
                <ShieldCheck className="h-4 w-4 text-[#F5C518]" strokeWidth={1.5} />
                {tamperLoading ? 'Running tamper test…' : 'Test the Truth Check'}
              </button>

              <a
                href={getReportDownloadUrl(result.job_id)}
                download={`truesky_report_${result.job_id}.png`}
                className="inline-flex w-full items-center justify-center gap-2 rounded-full bg-[#F5C518] px-6 py-2.5 text-sm font-semibold text-[#0D0B22] transition-opacity duration-200 hover:opacity-90"
              >
                <Download className="h-4 w-4" strokeWidth={1.5} />
                Download report
              </a>
            </div>

            {tamperError && (
              <div className="mt-3 flex items-start gap-2 rounded-xl border border-red-500/40 bg-red-950/30 p-3 text-xs text-red-200">
                <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-400" strokeWidth={1.5} />
                <span>{tamperError}</span>
              </div>
            )}

            {tamperResult && (
              <div className="mt-4 rounded-xl border border-[#2A2550] bg-[#0D0B22] p-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <p className="text-sm font-bold text-[#F5C518]">{tamperResult.summary}</p>
                  <span
                    className={`rounded-full border px-2.5 py-0.5 text-xs font-semibold ${
                      tamperResult.passed
                        ? 'border-emerald-500/40 bg-emerald-950/40 text-emerald-300'
                        : 'border-red-500/40 bg-red-950/40 text-red-300'
                    }`}
                  >
                    {tamperResult.passed ? 'Audit verified' : 'Missed target'}
                  </span>
                </div>
                <div className="mt-2.5 space-y-2 text-xs text-[#B9B4D6]">
                  <div>
                    <p className="font-semibold text-[#F3EEE3]">
                      Injected fake stars ({tamperResult.fake_stars_caught}/
                      {tamperResult.fake_stars_injected} caught):
                    </p>
                    <p className="tabular-nums mt-0.5">
                      {tamperResult.fake_coords
                        .map(([x, y]) => `(${Math.round(x)}, ${Math.round(y)})`)
                        .join(' · ')}
                    </p>
                  </div>
                  <div>
                    <p className="font-semibold text-[#F3EEE3]">
                      Dimmed real stars ({tamperResult.dimmed_stars_caught}/
                      {tamperResult.dimmed_stars_applied} caught):
                    </p>
                    <p className="tabular-nums mt-0.5">
                      {tamperResult.dimmed_coords
                        .map(([x, y]) => `(${Math.round(x)}, ${Math.round(y)})`)
                        .join(' · ')}
                    </p>
                  </div>
                </div>
              </div>
            )}
          </section>
        </div>

        {/* RIGHT COLUMN (sticky, fills remaining width and viewport height; image first below 1100px) */}
        <section className="order-1 flex flex-col overflow-hidden rounded-2xl border border-[#2A2550] bg-[#17142E] min-[1100px]:order-2 min-[1100px]:sticky min-[1100px]:top-4 min-[1100px]:h-[calc(100vh-160px)]">
          {/* View tabs + flagged-region toggle */}
          <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-[#2A2550] px-5 py-3">
            <div className="flex flex-wrap gap-2">
              {VIEW_TABS.map((tab) => {
                const active = activeTab === tab.id
                return (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => setActiveTab(tab.id)}
                    className={`rounded-full px-3.5 py-1.5 text-xs font-medium transition-colors duration-200 sm:text-sm ${
                      active
                        ? 'bg-[#F5C518] text-[#0D0B22]'
                        : 'border border-[#2A2550] bg-[#0D0B22] text-[#B9B4D6] hover:text-[#F3EEE3]'
                    }`}
                  >
                    {tab.label}
                  </button>
                )
              })}
            </div>

            {hasExtended && (
              <button
                type="button"
                onClick={() => setShowExtendedOverlay((v) => !v)}
                className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1.5 text-xs font-medium transition-colors ${
                  showExtendedOverlay
                    ? 'border-amber-400/60 bg-amber-950/40 text-amber-300'
                    : 'border-[#2A2550] bg-[#0D0B22] text-[#B9B4D6]'
                }`}
              >
                <AlertTriangle className="h-3.5 w-3.5" strokeWidth={1.5} />
                Flagged region marker ({s2.extended_signal_regions.length})
              </button>
            )}
          </div>

          {/* Full-image stage (object-fit: contain inside exact measured aspect box) */}
          <div
            ref={stageRef}
            className="flex min-h-[360px] flex-1 items-center justify-center overflow-hidden bg-[#0D0B22] p-2 min-[1100px]:min-h-0"
          >
            <div
              className="relative overflow-hidden"
              style={
                stageBox
                  ? { width: stageBox.w, height: stageBox.h }
                  : {
                      width: '100%',
                      aspectRatio: `${result.width} / ${result.height}`,
                    }
              }
            >
              {activeTab === 'normal' ? (
                <div className="relative h-full w-full">
                  <ReactCompareSlider
                    position={50}
                    itemOne={
                      <ReactCompareSliderImage
                        src={result.images.before}
                        alt="Before cleaning"
                        style={{ width: '100%', height: '100%', objectFit: 'contain' }}
                      />
                    }
                    itemTwo={
                      <ReactCompareSliderImage
                        src={result.images.after}
                        alt="After cleaning"
                        style={{ width: '100%', height: '100%', objectFit: 'contain' }}
                      />
                    }
                    style={{ width: '100%', height: '100%' }}
                  />
                  <span className="pointer-events-none absolute top-3 left-3 rounded-full border border-[#2A2550] bg-[#0D0B22]/90 px-3 py-1 text-xs font-medium text-[#F3EEE3]">
                    Before
                  </span>
                  <span className="pointer-events-none absolute top-3 right-3 rounded-full border border-[#2A2550] bg-[#0D0B22]/90 px-3 py-1 text-xs font-medium text-[#F5C518]">
                    After
                  </span>
                </div>
              ) : (
                <img
                  src={singleImageUrl}
                  alt={`${activeTab} view`}
                  className="block h-full w-full object-contain select-none"
                />
              )}

              {/* Vector extended-signal marker + non-overlapping label placed beside the gold outline */}
              {hasExtended && showExtendedOverlay && (
                <svg
                  viewBox={`0 0 ${result.width} ${result.height}`}
                  className="pointer-events-none absolute inset-0 h-full w-full"
                  preserveAspectRatio="none"
                >
                  {s2.extended_signal_regions.map((reg, idx) => {
                    const rad = Math.max(
                      80,
                      Math.min(480, Math.sqrt(reg.area_px / Math.PI) * 0.65)
                    )
                    const labelText = `Flagged area (${Math.round(reg.x)}, ${Math.round(reg.y)})`
                    const fontSize = Math.max(30, Math.round(result.width * 0.015))
                    const estTextW = Math.round(labelText.length * fontSize * 0.56)
                    const padX = Math.round(fontSize * 0.55)
                    const boxW = estTextW + padX * 2
                    const boxH = Math.round(fontSize * 1.55)

                    // Place label beside the gold circle on whichever side moves away from the 50% center slider handle
                    const midX = result.width * 0.5
                    const placeLeft = reg.x <= midX
                    const rawBoxX = placeLeft
                      ? reg.x - rad - 28 - boxW
                      : reg.x + rad + 28
                    const boxX = Math.max(
                      16,
                      Math.min(result.width - boxW - 16, rawBoxX)
                    )
                    const boxY = Math.max(
                      16,
                      Math.min(result.height - boxH - 16, reg.y - boxH * 0.5)
                    )

                    return (
                      <g key={idx}>
                        <circle
                          cx={reg.x}
                          cy={reg.y}
                          r={rad}
                          fill="rgba(245, 158, 11, 0.08)"
                          stroke="#F59E0B"
                          strokeWidth={Math.max(5, result.width * 0.0025)}
                          strokeDasharray={`${result.width * 0.012} ${result.width * 0.008}`}
                        />
                        <rect
                          x={boxX}
                          y={boxY}
                          width={boxW}
                          height={boxH}
                          rx={Math.round(boxH * 0.3)}
                          fill="#0D0B22"
                          fillOpacity={0.92}
                          stroke="#F59E0B"
                          strokeOpacity={0.65}
                          strokeWidth={Math.max(2, result.width * 0.001)}
                        />
                        <text
                          x={boxX + boxW * 0.5}
                          y={boxY + boxH * 0.67}
                          textAnchor="middle"
                          fill="#FBBF24"
                          fontSize={fontSize}
                          fontWeight="700"
                        >
                          {labelText}
                        </text>
                      </g>
                    )
                  })}
                </svg>
              )}
            </div>
          </div>

          {/* Dynamic Legend footer */}
          <div className="shrink-0 border-t border-[#2A2550] px-5 py-3 text-xs text-[#B9B4D6]">
            {activeTab === 'normal' && (
              <p>
                Both sides use the same sky-anchored asinh display stretch ({cl.background_method_label}). Truth Check uses linear data only ·{' '}
                {result.used_full_res ? 'Full resolution' : 'Working copy'}.
              </p>
            )}

            {activeTab === 'changemap' && (
              <div className="flex flex-wrap items-center gap-x-5 gap-y-1.5">
                <span className="inline-flex items-center gap-2">
                  <span className="h-2.5 w-2.5 rounded-full bg-[#408CFF]" />
                  Blue: Sky glow removed
                </span>
                <span className="inline-flex items-center gap-2">
                  <span className="h-2.5 w-2.5 rounded-full bg-[#FAD228]" />
                  Yellow: Trail filled (estimate)
                </span>
                <span className="inline-flex items-center gap-2">
                  <span className="h-2.5 w-2.5 rounded-full bg-[#F03CDC]" />
                  Magenta: Hot pixels fixed
                </span>
                <span className="inline-flex items-center gap-2">
                  <span className="h-2.5 w-2.5 rounded-full bg-[#3CD782]" />
                  Green: Noise smoothed (&gt; 1σ)
                </span>
              </div>
            )}

            {activeTab === 'staraudit' && (
              <div className="flex flex-wrap items-center gap-x-5 gap-y-1.5">
                <span className="inline-flex items-center gap-2">
                  <span className="h-2.5 w-2.5 rounded-full bg-[#22C55E]" />
                  Kept ({s2.kept_count})
                </span>
                <span className="inline-flex items-center gap-2">
                  <span className="h-2.5 w-2.5 rounded-full bg-[#F59E0B]" />
                  Brightness changed ({s2.brightness_changed_count})
                </span>
                <span className="inline-flex items-center gap-2">
                  <span className="h-2.5 w-2.5 rounded-full bg-[#EF4444]" />
                  Removed ({s2.removed_count})
                </span>
                <span className="inline-flex items-center gap-2">
                  <span className="h-2.5 w-2.5 rounded-full border border-[#F59E0B] bg-[#EF4444]" />
                  Invented ({s2.invented_count})
                </span>
              </div>
            )}

            {activeTab === 'removed' && (
              <div className="space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span>
                    Removed residuals ({s2.residual_star_count} star-shaped sources): Smooth{' '}
                    {(s2.energy_fractions.smooth * 100).toFixed(1)}% · Grain{' '}
                    {(s2.energy_fractions.noise * 100).toFixed(1)}% · Structured{' '}
                    {(s2.energy_fractions.structured * 100).toFixed(2)}%
                  </span>
                </div>
                <div className="flex h-1.5 w-full overflow-hidden rounded-full bg-[#0D0B22]">
                  <div
                    style={{ width: `${s2.energy_fractions.smooth * 100}%` }}
                    className="bg-[#408CFF]"
                  />
                  <div
                    style={{ width: `${s2.energy_fractions.noise * 100}%` }}
                    className="bg-[#3CD782]"
                  />
                  <div
                    style={{ width: `${s2.energy_fractions.structured * 100}%` }}
                    className="bg-[#EF4444]"
                  />
                </div>
              </div>
            )}

            {activeTab === 'background_model' && (
              <p>
                {cl.background_method_label}. Unevenness reduced from{' '}
                <span className="tabular-nums text-[#F3EEE3]">
                  {cl.unevenness_before.toFixed(4)}
                </span>{' '}
                to{' '}
                <span className="tabular-nums text-[#F3EEE3]">
                  {cl.unevenness_after.toFixed(4)}
                </span>{' '}
                (brightest on {cl.brightest_side}).
              </p>
            )}
          </div>
        </section>
      </div>
    </div>
  )
}
