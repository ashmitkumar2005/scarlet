import Bar from './Bar'

type BarChartProps = {
  values: number[]
  highlightedIndex: number
  tooltip: string
}

/** 31 bars, bottom-aligned and spread edge to edge. */
export default function BarChart({ values, highlightedIndex, tooltip }: BarChartProps) {
  return (
    <div className="absolute inset-0 flex items-end justify-between">
      {values.map((value, i) => (
        <Bar
          key={i}
          value={value}
          highlighted={i === highlightedIndex}
          tooltip={i === highlightedIndex ? tooltip : undefined}
        />
      ))}
    </div>
  )
}
