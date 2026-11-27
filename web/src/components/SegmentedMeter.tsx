/** The 3-segment progress strip pinned to the bottom of a stat card. */
export default function SegmentedMeter({
  segments,
  filled,
  color = '#0b0f1a',
}: {
  segments: number
  filled: number
  color?: string
}) {
  return (
    <div className="absolute right-[18px] bottom-3.5 left-[18px] flex gap-[5px]">
      {Array.from({ length: segments }, (_, i) => (
        <i
          key={i}
          className={`h-1 flex-1 rounded-[4px] ${i < filled ? '' : 'bg-seg'}`}
          style={i < filled ? { backgroundColor: color } : undefined}
        />
      ))}
    </div>
  )
}