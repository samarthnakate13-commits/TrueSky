import { useState } from 'react'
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

  const s2 = result.stage2_truth_check
  const s1 = result.stage1_calibration_audit
  const cal = result.calibration
  const cl = result.cleaning
  const hasExtended = s2.extended_signal_count > 0 && s2.extended_signal_regions.length > 0
  const scoreStyle = getScoreStyle(s2.score.score, hasExtended)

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
    <div className="fade-slide-in mx-auto max-w-6xl space-y-8 px-6 py-10">
      {/* Top metadata bar */}
      <header className="flex flex-col gap-4 border-b border-[#2A2550] pb-6 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <p className="text-xs font-medium tracking-wide text-[#A99BFF]">
            TrueSky Verification Report · {cl.background_method_label}
          </p>
          <h1 className="mt-1 text-2xl font-extrabold text-[#F3EEE3] sm:text-3xl">
            {result.filename}
          </h1>
          <p className="mt-1 text-sm text-[#B9B4D6]">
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
          className="inline-flex shrink-0 items-center gap-2 self-start rounded-full border border-[#2A2550] bg-[#17142E] px-5 py-2.5 text-sm font-medium text-[#F3EEE3] transition-colors duration-200 hover:border-[#F5C518] hover:text-[#F5C518]"
        >
          <RotateCcw className="h-4 w-4" strokeWidth={1.5} />
          New photo
        </button>
      </header>

      {/* 1. Stage 2 Truth Score Hero Card (Gold) + Secondary Stage 1 Calibration Card */}
      <section className="grid gap-6 lg:grid-cols-3">
        <div className="rounded-2xl border border-[#2A2550] bg-[#17142E] p-6 sm:p-8 lg:col-span-2">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div>
              <p className="text-xs font-semibold tracking-wider text-[#F5C518] uppercase">
                Stage 2 · Truth Check
              </p>
              <div className="mt-2 flex flex-wrap items-baseline gap-4">
                <span className={`tabular-nums text-6xl font-extrabold ${scoreStyle.scoreText}`}>
                  {s2.score.score.toFixed(1)}
                </span>
                <span
                  className={`inline-flex items-center rounded-full border px-3.5 py-1 text-sm font-semibold ${scoreStyle.badge}`}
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
              className="inline-flex items-center gap-1.5 rounded-full border border-[#2A2550] bg-[#0D0B22] px-3.5 py-1.5 text-xs text-[#B9B4D6] hover:border-[#F5C518]"
            >
              <Info className="h-3.5 w-3.5 text-[#F5C518]" strokeWidth={1.5} />
              Formula
            </button>
          </div>

          {showFormula && (
            <div className="mt-3 rounded-xl border border-[#2A2550] bg-[#0D0B22] px-4 py-2.5 text-xs text-[#B9B4D6]">
              <span className="font-medium text-[#F3EEE3]">Computed formula: </span>
              <span className="tabular-nums">{s2.score.formula_text}</span>
            </div>
          )}

          <p className="mt-5 text-base font-medium text-[#F3EEE3]">
            Stars: <span className="tabular-nums">{s2.before_total}</span> before →{' '}
            <span className="tabular-nums">{s2.after_total}</span> after ·{' '}
            <span className="tabular-nums text-amber-300">{s2.invented_count}</span> invented ·{' '}
            <span className="tabular-nums text-red-400">{s2.removed_count}</span> lost
          </p>

          <div className="mt-4 flex flex-wrap gap-x-6 gap-y-2 text-sm text-[#B9B4D6]">
            <span>
              Kept: <strong className="tabular-nums text-emerald-400">{s2.kept_count}</strong>
            </span>
            <span>
              Brightness changed (&gt;50%):{' '}
              <strong className="tabular-nums text-amber-300">
                {s2.brightness_changed_count}
              </strong>
            </span>
            <span>
              Median flux shift:{' '}
              <strong className="tabular-nums text-[#F3EEE3]">
                {s2.median_flux_change_pct.toFixed(2)}%
              </strong>
            </span>
            <span>
              Stars in removed part:{' '}
              <strong className="tabular-nums text-[#F3EEE3]">{s2.residual_star_count}</strong>
            </span>
            {s2.under_trail_count > 0 && (
              <span>
                Under trail (cannot verify):{' '}
                <strong className="tabular-nums text-[#FAD228]">{s2.under_trail_count}</strong>
              </span>
            )}
            {s2.excused_hot_pixels_count > 0 && (
              <span>
                Hot pixels fixed (not stars):{' '}
                <strong className="tabular-nums text-[#F03CDC]">
                  {s2.excused_hot_pixels_count}
                </strong>
              </span>
            )}
          </div>

          {hasExtended && (
            <div className="mt-5 rounded-xl border border-amber-400/50 bg-amber-950/30 p-4 text-sm text-amber-100">
              <div className="flex items-start gap-2.5">
                <AlertTriangle
                  className="mt-0.5 h-4 w-4 shrink-0 text-amber-400"
                  strokeWidth={1.5}
                />
                <div>
                  <p className="font-semibold text-amber-300">
                    Extended removed signal detected — check flagged areas
                  </p>
                  <p className="mt-1 text-amber-100/90">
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
            </div>
          )}
        </div>

        {/* Small secondary Stage 1 Calibration Audit card */}
        <aside className="flex flex-col justify-between rounded-2xl border border-[#2A2550] bg-[#17142E] p-6">
          <div>
            <p className="text-xs font-semibold tracking-wider text-[#A99BFF] uppercase">
              Stage 1 · Calibration
            </p>
            <h2 className="mt-1 font-serif text-2xl font-normal text-[#F3EEE3]">
              Calibration checked separately
            </h2>
            <p className="mt-2 text-sm text-[#B9B4D6]">{cal.status_label}</p>

            {cal.applied && s1 ? (
              <dl className="mt-5 grid grid-cols-2 gap-3 border-t border-[#2A2550] pt-4 text-sm">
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
              <p className="mt-4 rounded-xl border border-[#2A2550] bg-[#0D0B22] p-3 text-xs text-[#B9B4D6]">
                Stage 2 Truth Check ran directly against your uploaded frame without bias/dark/flat
                subtraction.
              </p>
            )}
          </div>

          <p className="mt-4 text-xs text-[#B9B4D6]">
            {cal.applied && cal.dark_exptime_s != null && cal.light_exptime_s != null
              ? `Dark ${cal.dark_exptime_s}s matched light ${cal.light_exptime_s}s`
              : 'Calibration never faked when masters are absent.'}
          </p>
        </aside>
      </section>

      {/* 2. Hero Sky Viewer Card */}
      <section className="overflow-hidden rounded-2xl border border-[#2A2550] bg-[#17142E]">
        {/* View toggle bar */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#2A2550] px-6 py-4">
          <div className="flex flex-wrap gap-2">
            {VIEW_TABS.map((tab) => {
              const active = activeTab === tab.id
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  className={`rounded-full px-4 py-1.5 text-sm font-medium transition-colors duration-200 ${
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
              className={`inline-flex items-center gap-1.5 rounded-full border px-3.5 py-1.5 text-xs font-medium transition-colors ${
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

        {/* Edge-to-edge real sky photo stage */}
        <div className="relative w-full bg-[#0D0B22]">
          {activeTab === 'normal' ? (
            <div className="relative">
              <ReactCompareSlider
                itemOne={
                  <ReactCompareSliderImage src={result.images.before} alt="Before cleaning" />
                }
                itemTwo={
                  <ReactCompareSliderImage src={result.images.after} alt="After cleaning" />
                }
                style={{ width: '100%', display: 'block' }}
              />
              <span className="pointer-events-none absolute top-4 left-4 rounded-full border border-[#2A2550] bg-[#0D0B22]/90 px-3 py-1 text-xs font-medium text-[#F3EEE3]">
                Before
              </span>
              <span className="pointer-events-none absolute top-4 right-4 rounded-full border border-[#2A2550] bg-[#0D0B22]/90 px-3 py-1 text-xs font-medium text-[#F5C518]">
                After
              </span>
            </div>
          ) : (
            <img
              src={singleImageUrl}
              alt={`${activeTab} view`}
              className="block h-auto w-full select-none"
            />
          )}

          {/* Vector extended-signal warning marker scaled to natural image dimensions */}
          {hasExtended && showExtendedOverlay && (
            <svg
              viewBox={`0 0 ${result.width} ${result.height}`}
              className="pointer-events-none absolute inset-0 h-full w-full"
              preserveAspectRatio="none"
            >
              {s2.extended_signal_regions.map((reg, idx) => {
                const rad = Math.max(80, Math.min(480, Math.sqrt(reg.area_px / Math.PI) * 0.65))
                return (
                  <g key={idx}>
                    <circle
                      cx={reg.x}
                      cy={reg.y}
                      r={rad}
                      fill="rgba(245, 158, 11, 0.08)"
                      stroke="#F59E0B"
                      strokeWidth={Math.max(4, result.width * 0.0025)}
                      strokeDasharray={`${result.width * 0.012} ${result.width * 0.008}`}
                    />
                    <text
                      x={reg.x}
                      y={Math.max(60, reg.y - rad - 18)}
                      textAnchor="middle"
                      fill="#FBBF24"
                      fontSize={Math.max(28, result.width * 0.016)}
                      fontWeight="700"
                    >
                      Flagged extended area ({Math.round(reg.x)}, {Math.round(reg.y)})
                    </text>
                  </g>
                )
              })}
            </svg>
          )}
        </div>

        {/* Dynamic Legend & metrics footer */}
        <div className="border-t border-[#2A2550] px-6 py-4 text-sm text-[#B9B4D6]">
          {activeTab === 'normal' && (
            <p>
              Both sides use the same sky-anchored asinh display stretch. Linear unstretched pixel
              data is used for all Truth Check measurements.
            </p>
          )}

          {activeTab === 'changemap' && (
            <div className="flex flex-wrap gap-x-6 gap-y-2">
              <span className="inline-flex items-center gap-2">
                <span className="h-3 w-3 rounded-full bg-[#408CFF]" />
                Blue: Background glow removed (0–40% heat)
              </span>
              <span className="inline-flex items-center gap-2">
                <span className="h-3 w-3 rounded-full bg-[#FAD228]" />
                Yellow: Satellite trail filled (estimate, not real data)
              </span>
              <span className="inline-flex items-center gap-2">
                <span className="h-3 w-3 rounded-full bg-[#F03CDC]" />
                Magenta: Hot pixels fixed (6 px circles)
              </span>
              <span className="inline-flex items-center gap-2">
                <span className="h-3 w-3 rounded-full bg-[#3CD782]" />
                Green: Noise smoothed (&gt; 1σ background grain)
              </span>
            </div>
          )}

          {activeTab === 'staraudit' && (
            <div className="flex flex-wrap gap-x-6 gap-y-2">
              <span className="inline-flex items-center gap-2">
                <span className="h-3 w-3 rounded-full bg-[#22C55E]" />
                Green circle: Kept star ({s2.kept_count})
              </span>
              <span className="inline-flex items-center gap-2">
                <span className="h-3 w-3 rounded-full bg-[#F59E0B]" />
                Orange circle: Brightness changed ({s2.brightness_changed_count})
              </span>
              <span className="inline-flex items-center gap-2">
                <span className="h-3 w-3 rounded-full bg-[#EF4444]" />
                Red circle: Removed ({s2.removed_count})
              </span>
              <span className="inline-flex items-center gap-2">
                <span className="h-3 w-3 rounded-full border-2 border-[#F59E0B] bg-[#EF4444]" />
                Red X + orange circle: Invented ({s2.invented_count})
              </span>
            </div>
          )}

          {activeTab === 'removed' && (
            <div className="space-y-3">
              <p>
                Non-background pixels removed (amber = signal removed, blue = slight negative
                grain): {s2.residual_star_count} star-shaped sources detected.
              </p>
              <div className="space-y-1.5">
                <div className="flex justify-between text-xs">
                  <span>
                    Smooth glow {(s2.energy_fractions.smooth * 100).toFixed(1)}% · Random grain{' '}
                    {(s2.energy_fractions.noise * 100).toFixed(1)}% · Structured{' '}
                    {(s2.energy_fractions.structured * 100).toFixed(2)}%
                  </span>
                </div>
                <div className="flex h-2 w-full overflow-hidden rounded-full bg-[#0D0B22]">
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
            </div>
          )}

          {activeTab === 'background_model' && (
            <p>
              Extracted sky gradient ({cl.background_method_label}). Unevenness reduced from{' '}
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

          <p className="mt-2 text-xs text-[#B9B4D6]/80">
            Truth Check resolution: {result.used_full_res ? 'Full resolution' : 'Working copy (downscaled for speed)'}.
          </p>
        </div>
      </section>

      {/* 3. What we changed and why */}
      <section className="space-y-5">
        <div>
          <h2 className="font-serif text-3xl font-normal text-[#F3EEE3]">
            What we changed and why
          </h2>
          <p className="mt-1 text-sm text-[#B9B4D6]">
            Every sentence below is generated directly from measurements of this photo.
          </p>
        </div>

        <div className="grid gap-5 md:grid-cols-2">
          {result.explanations.map((card: ExplanationCard) => {
            const tok = colorToken(card.color)
            return (
              <article
                key={card.id}
                className="rounded-2xl border border-[#2A2550] bg-[#17142E] p-6"
              >
                <div className="flex items-center gap-2.5">
                  <span className={`h-2.5 w-2.5 rounded-full ${tok.dot}`} />
                  <span className={tok.iconText}>
                    <CardIcon name={card.icon} />
                  </span>
                  <h3 className="font-serif text-xl font-normal text-[#F3EEE3]">
                    {card.title}
                  </h3>
                </div>

                <div className="mt-3 space-y-2 text-[15px] leading-relaxed text-[#F3EEE3]/90">
                  {card.sentences.map((s, i) => (
                    <p key={i}>{s}</p>
                  ))}
                </div>

                {card.details.length > 0 && (
                  <ul className="mt-4 space-y-1 border-t border-[#2A2550] pt-3 text-xs text-[#B9B4D6]">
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
        </div>
      </section>

      {/* 4. Actions: Test the Truth Check & Download report */}
      <section className="rounded-2xl border border-[#2A2550] bg-[#17142E] p-6 sm:p-8">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="font-serif text-2xl font-normal text-[#F3EEE3]">
              Verify the verifier &amp; export
            </h2>
            <p className="mt-1 text-sm text-[#B9B4D6]">
              Inject 5 synthetic stars and dim 5 real stars by 80% on your cleaned frame to test
              whether Truth Check catches every tamper.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <button
              type="button"
              disabled={tamperLoading}
              onClick={handleTamperClick}
              className="inline-flex items-center gap-2 rounded-full border border-[#2A2550] bg-[#0D0B22] px-5 py-2.5 text-sm font-medium text-[#F3EEE3] transition-colors duration-200 hover:border-[#F5C518] hover:text-[#F5C518] disabled:opacity-50"
            >
              <ShieldCheck className="h-4 w-4 text-[#F5C518]" strokeWidth={1.5} />
              {tamperLoading ? 'Running tamper test…' : 'Test the Truth Check'}
            </button>

            <a
              href={getReportDownloadUrl(result.job_id)}
              download={`truesky_report_${result.job_id}.png`}
              className="inline-flex items-center gap-2 rounded-full bg-[#F5C518] px-6 py-2.5 text-sm font-semibold text-[#0D0B22] transition-opacity duration-200 hover:opacity-90"
            >
              <Download className="h-4 w-4" strokeWidth={1.5} />
              Download report
            </a>
          </div>
        </div>

        {tamperError && (
          <div className="mt-4 flex items-start gap-2 rounded-xl border border-red-500/40 bg-red-950/30 p-3 text-sm text-red-200">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-400" strokeWidth={1.5} />
            <span>{tamperError}</span>
          </div>
        )}

        {tamperResult && (
          <div className="mt-5 rounded-xl border border-[#2A2550] bg-[#0D0B22] p-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className="text-base font-bold text-[#F5C518]">{tamperResult.summary}</p>
              <span
                className={`rounded-full border px-3 py-0.5 text-xs font-semibold ${
                  tamperResult.passed
                    ? 'border-emerald-500/40 bg-emerald-950/40 text-emerald-300'
                    : 'border-red-500/40 bg-red-950/40 text-red-300'
                }`}
              >
                {tamperResult.passed ? 'Audit verified' : 'Missed target'}
              </span>
            </div>
            <div className="mt-3 grid gap-3 text-xs text-[#B9B4D6] sm:grid-cols-2">
              <div>
                <p className="font-semibold text-[#F3EEE3]">
                  Injected fake stars ({tamperResult.fake_stars_caught}/
                  {tamperResult.fake_stars_injected} caught):
                </p>
                <p className="tabular-nums mt-1">
                  {tamperResult.fake_coords
                    .map(([x, y]) => `(${Math.round(x)}, ${Math.round(y)})`)
                    .join(' · ')}
                </p>
              </div>
              <div>
                <p className="font-semibold text-[#F3EEE3]">
                  Dimmed real stars by 80% ({tamperResult.dimmed_stars_caught}/
                  {tamperResult.dimmed_stars_applied} caught):
                </p>
                <p className="tabular-nums mt-1">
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
  )
}
