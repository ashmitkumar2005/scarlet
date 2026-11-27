/** The 40 tick marks under the budget figure; the first `filled` are solid white. */
export default function ProgressTicks({
  total,
  filled,
  color = '#ffffff',
}: {
  total: number
  filled: number
  color?: string
}) {
  return (
    <div className="flex items-center gap-[3.5px]">
      {Array.from({ length: total }, (_, i) => (
        <i
          key={i}
          className={`h-[11px] w-0.5 rounded-[2px] ${i < filled ? '' : 'bg-white/45'}`}
          style={i < filled ? { backgroundColor: color } : undefined}
        />
      ))}
    </div>
  )
}
