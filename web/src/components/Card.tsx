import type { ReactNode } from 'react'

/** The frosted glass card used by every panel on the page. */
export default function Card({
  children,
  className = '',
}: {
  children: ReactNode
  className?: string
}) {
  return (
    <div
      className={`rounded-card border border-glass-line bg-glass shadow-glass backdrop-blur-[20px] ${className}`}
    >
      {children}
    </div>
  )
}
