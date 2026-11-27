import type { ReactNode } from 'react'

/** Small count pill on a nav row (e.g. Approvals "3"). */
export default function NavBadge({ children }: { children: ReactNode }) {
  return (
    <span className="ml-auto grid h-[17px] min-w-[22px] place-items-center rounded-pill bg-nav-badge-bg text-10 font-semibold text-nav-badge-ink">
      {children}
    </span>
  )
}
