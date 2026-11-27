import { ArrowUpRight, Users } from 'lucide-react'
import Card from './Card'
import IconCircle from './IconCircle'
import SegmentedMeter from './SegmentedMeter'
import { queueStatus } from '../data/dashboard'

function queueFilled(count: number): number {
  if (count === 0) return 0
  if (count <= 3) return 1
  if (count <= 5) return 2
  return 3
}

function queueColor(count: number): string {
  if (count <= 3) return '#22A06B'
  if (count <= 5) return '#D9962B'
  return '#EF4444'
}

/** Row 1, col 2 — the "Queue Status" glass stat card. */
export default function StatCard() {
  return (
    <Card className="relative px-[18px] py-4">
      <div className="flex items-center gap-[9px] text-12 text-stat">
        <Users size={14} strokeWidth={1.8} />
        {queueStatus.title}
      </div>

      <IconCircle className="absolute top-3.5 right-4 bg-iconcircle-soft">
        <ArrowUpRight size={13} strokeWidth={1.8} />
      </IconCircle>

      <div className="mt-5 text-52 leading-none font-extralight tracking-[1px]">
        {queueStatus.count}
        <small className="ml-1.5 text-16 font-light text-muted">{queueStatus.total}</small>
      </div>

      <SegmentedMeter
        segments={queueStatus.segments}
        filled={queueFilled(queueStatus.count)}
        color={queueColor(queueStatus.count)}
      />
    </Card>
  )
}
