import type { Status } from '../data/dashboard'

const TONES: Record<Status, string> = {
  active: 'bg-green-soft text-green',
  completed: 'bg-green-soft text-green',
  paused: 'bg-amber-soft text-amber',
}

/** Pill status badge with a 5px dot in the current colour. */
export default function StatusBadge({
  status,
  children,
}: {
  status: Status
  children: string
}) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-pill px-2.5 py-[3px] text-9p5 font-medium ${TONES[status]}`}
    >
      <i className="size-[5px] rounded-full bg-current" />
      {children}
    </span>
  )
}
