import PageHeader from './PageHeader'
import BudgetCard from './BudgetCard'
import StatCard from './StatCard'
import PendingCard from './PendingCard'
import SpendingActivityCard from './SpendingActivityCard'
import ApprovalCard from './ApprovalCard'
import AgentWalletsCard from './AgentWalletsCard'
import PaymentsCard from './PaymentsCard'

/**
 * The main column: page header + the 2-column / 4-row card grid.
 */
export default function MainArea() {
  return (
    <section className="flex min-h-0 flex-1 flex-col overflow-hidden pt-[26px] pr-[26px] pb-0 pl-[22px]">
      <PageHeader />

      <div className="grid min-h-0 flex-1 grid-cols-[864px_1fr] grid-rows-[142px 200px 215px 1fr] gap-2.5">
        {/* row 1 — its own 3-column grid spanning both columns */}
        <div className="col-span-2 grid grid-cols-[726px_1fr_1fr] gap-3.5">
          <BudgetCard />
          <StatCard />
          <PendingCard />
        </div>

        <SpendingActivityCard />
        <ApprovalCard />
        <AgentWalletsCard />
        <PaymentsCard />
      </div>
    </section>
  )
}
