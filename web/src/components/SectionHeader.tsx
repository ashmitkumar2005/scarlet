import type { LucideIcon } from 'lucide-react'
import type { ReactNode } from 'react'
import IconCircle from './IconCircle'

type SectionHeaderProps = {
  icon: LucideIcon
  title: string
  /** extra content pushed to the far right (pills, buttons) */
  children?: ReactNode
  /** drop the soft circle behind the icon (wallet / file glyphs sit bare) */
  bareIcon?: boolean
  iconClassName?: string
}

/** Card header: icon circle + 13px/500 title + optional right-hand controls. */
export default function SectionHeader({
  icon: Icon,
  title,
  children,
  bareIcon,
  iconClassName = '',
}: SectionHeaderProps) {
  return (
    <div className="flex items-center gap-2.5 text-13 font-medium">
      <IconCircle className={bareIcon ? 'bg-transparent' : 'bg-iconcircle'}>
        <Icon size={13} strokeWidth={1.8} className={iconClassName} />
      </IconCircle>
      {title}
      {children}
    </div>
  )
}
