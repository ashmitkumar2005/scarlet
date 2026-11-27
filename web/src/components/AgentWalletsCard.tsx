import { ArrowRight, Package } from 'lucide-react'
import Card from './Card'
import SectionHeader from './SectionHeader'
import ViewAllPill from './ViewAllPill'
import TableHeaderRow from './TableHeaderRow'
import AgentRow from './AgentRow'
import { WALLET_GRID } from './gridTemplates'
import { recentGaps } from '../data/dashboard'

/** Row 3, col 1 — the agent wallets table. */
export default function AgentWalletsCard() {
  return (
    <Card className="col-start-1 px-5 py-3.5">
      <SectionHeader icon={Package} title={recentGaps.title} bareIcon>
        <ViewAllPill>
          {recentGaps.viewAll} <ArrowRight size={10.5} strokeWidth={1.8} />
        </ViewAllPill>
      </SectionHeader>

      <div className="mt-1.5">
        <TableHeaderRow template={WALLET_GRID} labels={recentGaps.columns} />
        {recentGaps.rows.map((row) => (
          <AgentRow key={row.name} row={row} />
        ))}
      </div>
    </Card>
  )
}
