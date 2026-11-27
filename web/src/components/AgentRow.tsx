import DataRow from './DataRow'
import AgentGlyph from './AgentGlyph'
import StatusBadge from './StatusBadge'
import DotsMenu from './DotsMenu'
import { WALLET_GRID } from './gridTemplates'
import type { WalletRow } from '../data/dashboard'

/** One agent wallet row: name cell, budget, spent, remaining, status, menu. */
export default function AgentRow({ row }: { row: WalletRow }) {
  return (
    <DataRow template={WALLET_GRID}>
      <div className="flex items-center gap-3 text-11p5 font-medium">
        <AgentGlyph name={row.icon} />
        {row.name}
      </div>
      <span>{row.budget}</span>
      <span>{row.spent}</span>
      <span>{row.remaining}</span>
      <span>
        <StatusBadge status={row.status}>{row.statusLabel}</StatusBadge>
      </span>
      <DotsMenu />
    </DataRow>
  )
}
