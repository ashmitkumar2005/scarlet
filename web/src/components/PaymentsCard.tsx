import { ArrowRight, Clock, Download } from 'lucide-react'
import Card from './Card'
import SectionHeader from './SectionHeader'
import ViewAllPill from './ViewAllPill'
import TableHeaderRow from './TableHeaderRow'
import PaymentRow from './PaymentRow'
import { PAYMENT_GRID } from './gridTemplates'
import { queueHistory } from '../data/dashboard'

/** Row 4 — the recent payments table, stretching to the bottom of the window. */
export default function PaymentsCard() {
  return (
    <Card className="col-span-2 rounded-t-card rounded-b-none px-5 py-3.5">
      <SectionHeader icon={Clock} title={queueHistory.title} bareIcon>
        <ViewAllPill>
          {queueHistory.viewAll} <ArrowRight size={10.5} strokeWidth={1.8} />
        </ViewAllPill>
        <div className="ml-2.5 grid size-[30px] shrink-0 place-items-center rounded-full bg-dark text-14 text-white">
          <Download size={14} strokeWidth={1.8} />
        </div>
      </SectionHeader>

      <div className="mt-1.5">
        <TableHeaderRow template={PAYMENT_GRID} labels={queueHistory.columns} />
        {queueHistory.rows.map((row) => (
          <PaymentRow key={row.date} row={row} />
        ))}
      </div>
    </Card>
  )
}
