import { Building, ChevronDown } from 'lucide-react'
import { workspace } from '../data/dashboard'

/** Full-pill workspace picker: building glyph, workspace name, chevron pushed right. */
export default function WorkspaceSwitcher() {
  return (
    <div
      role="button"
      tabIndex={0}
      className="my-[22px] flex h-10 cursor-pointer items-center gap-2.5 rounded-pill bg-panel px-3.5 text-13p5 font-medium shadow-soft transition-colors duration-150 hover:bg-white"
    >
      <Building size={15} strokeWidth={1.8} className="text-ws-icon" />
      {workspace.name}
      <ChevronDown size={14} strokeWidth={1.8} className="ml-auto" />
    </div>
  )
}
