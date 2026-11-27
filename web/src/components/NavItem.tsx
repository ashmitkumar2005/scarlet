import type { LucideIcon } from 'lucide-react'
import NavBadge from './NavBadge'

type NavItemProps = {
  label: string
  icon: LucideIcon
  active?: boolean
  badge?: string
  /** "sm" is the shorter footer variant (36px instead of 40px) */
  size?: 'md' | 'sm'
  /** Called when the item is clicked; the parent decides what "active" means. */
  onSelect?: (label: string) => void
}

/** A single sidebar nav row — 40px pill (36px in the footer). */
export default function NavItem({
  label,
  icon: Icon,
  active,
  badge,
  size = 'md',
  onSelect,
}: NavItemProps) {
  return (
    <a
      href="#"
      data-nav-label={label}
      onClick={(e) => {
        e.preventDefault()
        onSelect?.(label)
      }}
      className={[
        'relative z-10 flex cursor-pointer select-none items-center gap-3 rounded-pill px-4 text-13p5 transition-colors duration-150',
        size === 'sm' ? 'h-9 text-nav-foot' : 'h-10 text-nav',
        active ? 'font-medium text-white' : 'hover:text-ink',
      ]
        .filter(Boolean)
        .join(' ')}
    >
      <Icon size={16} strokeWidth={1.8} />
      {label}
      {badge ? <NavBadge>{badge}</NavBadge> : null}
    </a>
  )
}
