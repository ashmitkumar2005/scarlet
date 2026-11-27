import { Calendar, ChevronDown, Plus } from 'lucide-react'
import PillButton from './PillButton'
import CircleButton from './CircleButton'
import { header } from '../data/dashboard'

/** "Overview" title, subtitle and the three right-hand controls. */
export default function PageHeader() {
  return (
    <div className="mb-4 flex h-[62px] items-start">
      <div>
        <h1 className="text-36 leading-[1.05] font-light tracking-[1.5px]">{header.title}</h1>
        <p className="mt-1.5 text-12 text-muted">{header.subtitle}</p>
      </div>

      <div className="ml-auto flex items-center gap-2.5 pt-0.5">
        <PillButton variant="white" icon={Calendar} trailing={ChevronDown}>
          {header.period}
        </PillButton>
        <PillButton variant="dark">{header.primaryAction}</PillButton>
        <CircleButton>
          <Plus size={15} strokeWidth={1.8} />
        </CircleButton>
      </div>
    </div>
  )
}
