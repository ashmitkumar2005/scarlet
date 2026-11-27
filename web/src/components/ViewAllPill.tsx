import type { ReactNode } from 'react'

/** 28px "View agents →" / "View all payments →" pill, pushed to the far right of a header. */
export default function ViewAllPill({ children }: { children: ReactNode }) {
  return (
    <div className="ml-auto flex h-7 items-center gap-2 rounded-pill border border-line-soft bg-panel px-3.5 text-10p5 font-medium">
      {children}
    </div>
  )
}
