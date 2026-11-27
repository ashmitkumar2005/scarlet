type XLabel = {
  label: string
  /** position along the plot area, as a CSS percentage */
  left: string
  strong?: boolean
}

/** X axis labels, each centred on its tick position and sitting 20px under the bars. */
export default function ChartXAxis({ labels }: { labels: XLabel[] }) {
  return (
    <div className="absolute inset-x-0 -bottom-5 text-9p5 text-axis">
      {labels.map((item) => (
        <span
          key={item.label}
          className="absolute -translate-x-1/2 whitespace-nowrap"
          style={{ left: item.left }}
        >
          {item.strong ? <b className="font-semibold text-ink">{item.label}</b> : item.label}
        </span>
      ))}
    </div>
  )
}
