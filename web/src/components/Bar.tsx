import ChartTooltip from './ChartTooltip'

type BarProps = {
  /** raw data value — rendered height is value * 1.15 px */
  value: number
  highlighted?: boolean
  tooltip?: string
}

/** A single 12px bar; the highlighted one hosts the tooltip. */
export default function Bar({ value, highlighted, tooltip }: BarProps) {
  return (
    <i
      className={`w-3 rounded-t-bar rounded-b-[2px] ${highlighted ? 'relative bg-bar-hl' : 'bg-bar'}`}
      style={{ height: Math.max(2, value * 1.15) }}
    >
      {tooltip ? <ChartTooltip label={tooltip} /> : null}
    </i>
  )
}
