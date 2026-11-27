/**
 * Three overlapping frosted rounded squares in the top-right of the budget card.
 * Rendered back-to-front exactly as in the reference.
 */
const SQUARES = [
  { right: 40, top: 26, size: 70, rotate: -8 },
  { right: 62, top: 18, size: 76, rotate: -4 },
  { right: 20, top: 6, size: 84, rotate: 6 },
]

export default function GlassStack() {
  return (
    <>
      {SQUARES.map((s) => (
        <div
          key={`${s.right}-${s.top}`}
          className="glass-square absolute rounded-glass"
          style={{
            right: s.right,
            top: s.top,
            width: s.size,
            height: s.size,
            transform: `rotate(${s.rotate}deg)`,
          }}
        />
      ))}
    </>
  )
}
