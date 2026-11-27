import DataRow from './DataRow'
import AgentGlyph from './AgentGlyph'
import StatusBadge from './StatusBadge'
import DotsMenu from './DotsMenu'
import { PAYMENT_GRID } from './gridTemplates'
import type { PaymentRecord } from '../data/dashboard'

/** One payment row: date, agent, description, amount, status, menu. */
export default function PaymentRow({ row }: { row: PaymentRecord }) {
  return (
    <DataRow template={PAYMENT_GRID}>
      <span>{row.date}</span>
      <div className="flex items-center gap-3 text-11p5 font-medium">
        <AgentGlyph name={row.icon} />
        {row.agent}
      </div>
      <span>{row.description}</span>
      <span>{row.amount}</span>
      <span>
        <StatusBadge status={row.status}>{row.statusLabel}</StatusBadge>
      </span>
      <DotsMenu />
    </DataRow>
  )
}
