declare module 'three'

declare module 'vanta/dist/vanta.rings.min' {
  export interface VantaEffect {
    destroy: () => void
  }

  export interface VantaRingsOptions {
    el: HTMLElement
    THREE?: unknown
    mouseControls?: boolean
    touchControls?: boolean
    gyroControls?: boolean
    minHeight?: number
    minWidth?: number
    scale?: number
    scaleMobile?: number
    color?: number
    backgroundColor?: number
    backgroundAlpha?: number
  }

  export default function RINGS(options: VantaRingsOptions): VantaEffect
}
