/** Soft white wave along the bottom of the pending-approvals card. */
export default function WaveShape() {
  return (
    <svg
      viewBox="0 0 240 60"
      preserveAspectRatio="none"
      aria-hidden="true"
      className="absolute inset-x-0 bottom-0 h-[60px] opacity-70"
    >
      <path
        d="M0 40 C40 10 80 55 130 38 C170 24 200 20 240 36 L240 60 L0 60Z"
        fill="rgba(255,255,255,.35)"
      />
    </svg>
  )
}
