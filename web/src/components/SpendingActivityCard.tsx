import { BarChart as BarChartIcon } from 'lucide-react'
import Card from './Card'
import SectionHeader from './SectionHeader'
import BarChart from './BarChart'
import ChartXAxis from './ChartXAxis'
import ChartYAxis from './ChartYAxis'
import { queueActivity } from '../data/dashboard'

/** Row 2, col 1 — the monthly queue activity card and its bar chart. */
export default function SpendingActivityCard() {
  return (
    <Card className="relative col-start-1 px-6 py-4">
      <SectionHeader icon={BarChartIcon} title={queueActivity.title} />

      <div className="mt-5 flex items-baseline gap-2 text-46 leading-none font-extralight tracking-[1px]">
        {queueActivity.peak}
        <small className="text-15 font-light text-num-soft">{queueActivity.currency}</small>
      </div>
      <div className="mt-1.5 text-11 text-muted">{queueActivity.caption}</div>

      {/* plot area */}
      <div className="absolute top-[52px] right-6 bottom-[30px] left-[225px]">
        <ChartYAxis labels={queueActivity.yLabels} />
        <BarChart
          values={queueActivity.bars}
          highlightedIndex={queueActivity.highlightedIndex}
          tooltip={queueActivity.tooltip}
        />
        <ChartXAxis labels={queueActivity.xLabels} />
      </div>
    </Card>
  )
}
