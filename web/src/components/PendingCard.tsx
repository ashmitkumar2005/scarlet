import { AlertTriangle, ArrowUpRight } from 'lucide-react'
import IconCircle from './IconCircle'
import WaveShape from './WaveShape'
import { alerts } from '../data/dashboard'

/** Row 1, col 3 — the blue "Alerts" card with the soft wave. */
export default function PendingCard() {
  const subLabel =
    alerts.count === 0
      ? alerts.emptyText
      : `${alerts.count} ${alerts.activeText}`

  return (
    <div className="relative rounded-card border border-[rgba(255,255,255,0.6)] bg-pending px-[18px] py-4 shadow-glass backdrop-blur-[20px]">
      <WaveShape />

      <div className="relative flex items-center gap-[9px] text-12 text-approval-title">
        <AlertTriangle size={14} strokeWidth={1.8} />
        {alerts.title}
      </div>

      <IconCircle className="absolute top-3.5 right-4 bg-white">
        <ArrowUpRight size={13} strokeWidth={1.8} />
      </IconCircle>

      <div className="relative mt-5 text-52 leading-none font-extralight tracking-[1px] text-approval-num">
        {alerts.count}
      </div>

      <div className="relative mt-1.5 text-12 text-muted">{subLabel}</div>
    </div>
  )
}
