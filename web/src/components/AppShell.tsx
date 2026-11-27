import type { ReactNode } from 'react'

/**
 * The rounded "window" the whole app sits inside: inset 18px top, 22px sides,
 * flush with the bottom, radius 26px 26px 0 0.
 */
export default function AppShell({ children }: { children: ReactNode }) {
  return (
    <div className="absolute inset-x-[22px] top-[18px] bottom-0 flex overflow-hidden rounded-t-shell border border-shell-line bg-shell shadow-shell">
      {children}
    </div>
  )
}
