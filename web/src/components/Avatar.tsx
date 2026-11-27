/** 36px gradient avatar with initials. */
export default function Avatar({ initials }: { initials: string }) {
  return (
    <div className="grid size-9 shrink-0 place-items-center rounded-full bg-linear-[135deg,var(--color-avatar-from),var(--color-avatar-to)] text-11 font-medium text-white">
      {initials}
    </div>
  )
}
