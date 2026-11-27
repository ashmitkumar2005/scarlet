import { BarChart, Search, Settings } from 'lucide-react'
import type { LucideIcon } from 'lucide-react'

/** Small blue glyph that prefixes an agent name in the tables. */
const GLYPHS: Record<string, LucideIcon> = {
  search: Search,
  barchart: BarChart,
  gear: Settings,
}

export default function AgentGlyph({ name }: { name: string }) {
  const Icon = GLYPHS[name] ?? Search
  return <Icon size={14} strokeWidth={1.8} className="text-blue-ink" />
}
