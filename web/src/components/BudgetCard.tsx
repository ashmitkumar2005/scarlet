import { shelfHealth } from '../data/dashboard'
import BudgetProgress from './BudgetProgress'
import GlassStack from './GlassStack'

/**
 * Row 1, col 1 — the blue "Shelf Health" card.
 * Not a glass card: it has its own gradient, no border, no blur.
 */
export default function BudgetCard() {
  return (
    <div className="relative overflow-hidden rounded-card bg-budget px-6 py-[18px] text-white shadow-budget">
      <div className="text-12 opacity-85">{shelfHealth.label}</div>

      <div className="mt-1.5 flex items-baseline gap-2.5">
        <span className="text-60 leading-none font-extralight tracking-[1px]">{shelfHealth.gaps}</span>
        <span className="text-17 font-medium">gaps</span>
      </div>

      <BudgetProgress />
      <GlassStack />
    </div>
  )
}
