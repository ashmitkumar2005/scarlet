/** Y axis labels, spread evenly down the plot area and right-aligned 30px to its left. */
export default function ChartYAxis({ labels }: { labels: string[] }) {
  return (
    <div className="absolute top-0 bottom-0 left-[-30px] flex w-5 flex-col justify-between text-right text-10 text-axis">
      {labels.map((label) => (
        <span key={label}>{label}</span>
      ))}
    </div>
  )
}
