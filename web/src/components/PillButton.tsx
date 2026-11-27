import type { LucideIcon } from 'lucide-react'
import type { ReactNode } from 'react'

type PillButtonProps = {
  children: ReactNode
  variant?: 'white' | 'dark'
  icon?: LucideIcon
  trailing?: LucideIcon
}

/** 36px pill button used in the page header. */
export default function PillButton({
  children,
  variant = 'white',
  icon: Icon,
  trailing: Trailing,
}: PillButtonProps) {
  return (
    <div
      role="button"
      tabIndex={0}
      className={[
        'flex h-9 cursor-pointer items-center gap-[9px] rounded-pill px-4 text-12p5 transition-colors duration-150',
        variant === 'dark' ? 'bg-dark font-medium text-white hover:bg-[#1a2233]' : 'border border-glass-line bg-panel hover:bg-white',
      ].join(' ')}
    >
      {Icon ? <Icon size={12.5} strokeWidth={1.8} /> : null}
      {children}
      {Trailing ? <Trailing size={12.5} strokeWidth={1.8} /> : null}
    </div>
  )
}
