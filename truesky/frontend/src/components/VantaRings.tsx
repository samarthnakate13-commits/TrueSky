import { useEffect, useRef } from 'react'
import * as THREE from 'three'
import RINGS, { type VantaEffect } from 'vanta/dist/vanta.rings.min'

export function VantaRings() {
  const containerRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    const el = containerRef.current
    if (!el) return

    const motionQuery = window.matchMedia('(prefers-reduced-motion: reduce)')
    if (motionQuery.matches || window.innerWidth < 768) {
      return
    }

    let effect: VantaEffect | null = null
    let cancelled = false

    const init = () => {
      if (cancelled || !containerRef.current) return
      if (window.innerWidth < 768 || motionQuery.matches) return
      try {
        ;(window as unknown as { THREE?: typeof THREE }).THREE = THREE
        effect = RINGS({
          el: containerRef.current,
          THREE,
          mouseControls: false,
          touchControls: false,
          gyroControls: false,
          minHeight: 200,
          minWidth: 200,
          scale: 1,
          scaleMobile: 1,
          color: 0xa99bff,
          backgroundColor: 0x0d0b22,
          backgroundAlpha: 0,
        })
      } catch {
        // Skip silently if WebGL is unavailable
      }
    }

    init()

    const handleResize = () => {
      if (window.innerWidth < 768 && effect) {
        effect.destroy()
        effect = null
      } else if (window.innerWidth >= 768 && !effect && !motionQuery.matches) {
        init()
      }
    }

    window.addEventListener('resize', handleResize)
    return () => {
      cancelled = true
      window.removeEventListener('resize', handleResize)
      if (effect) {
        effect.destroy()
        effect = null
      }
    }
  }, [])

  return (
    <div
      ref={containerRef}
      aria-hidden="true"
      className="pointer-events-none fixed right-0 bottom-0 z-10 hidden h-[360px] w-[360px] md:block"
      style={{
        opacity: 0.35,
        maskImage: 'radial-gradient(circle at 72% 72%, black 18%, transparent 72%)',
        WebkitMaskImage: 'radial-gradient(circle at 72% 72%, black 18%, transparent 72%)',
      }}
    />
  )
}
