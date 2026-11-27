import { shelfHealth } from '../data/dashboard'
import ProgressTicks from './ProgressTicks'

/** Bottom-of-card progress strip: label, 40 ticks, percentage pill. */
export default function BudgetProgress() {
  const healthColor =
    shelfHealth.gaps === 0 ? '#22A06B' : shelfHealth.gaps <= 2 ? '#D9962B' : '#EF4444'
  const percent = Math.round((shelfHealth.ticksFilled / shelfHealth.ticksTotal) * 100) + '%'

  return (
    <div className="absolute bottom-4 left-6 flex items-center gap-3.5 text-11 opacity-95">
      <span>{shelfHealth.products} products · {shelfHealth.rows} rows</span>
      <ProgressTicks
        total={shelfHealth.ticksTotal}
        filled={shelfHealth.ticksFilled}
        color={healthColor}
      />
      <span
        className="rounded-pill bg-white px-[11px] py-[3px] text-11 font-semibold"
        style={{ color: healthColor }}
      >
        {percent}
      </span>
    </div>
  )
}
