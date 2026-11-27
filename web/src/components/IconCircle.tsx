import type { ReactNode } from 'react'

type IconCircleProps = {
  children: ReactNode
  /** extra surface/tone classes, e.g. "bg-approval-circle text-blue" */
  className?: string
  size?: 26 | 28 | 30
}

/** The small icon badge used inside card headers (28px by default). */
export default function IconCircle({ children, className = '', size = 28 }: IconCircleProps) {
  const sizeClass = size === 30 ? 'size-[30px]' : size === 26 ? 'size-[26px]' : 'size-7'
  return (
    <div
      className={`grid ${sizeClass} shrink-0 place-items-center rounded-full text-13 ${className}`}
    >
      {children}
    </div>
  )
}
