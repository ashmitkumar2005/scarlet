import { ChevronRight } from 'lucide-react'
import Avatar from './Avatar'
import { user } from '../data/dashboard'

/** Bottom user pill: avatar, name, email, chevron. */
export default function UserCard() {
  return (
    <div
      role="button"
      tabIndex={0}
      className="mt-2.5 flex h-14 cursor-pointer items-center gap-[11px] rounded-pill border border-glass-line bg-user pr-3.5 pl-2 transition-colors duration-150 hover:bg-white/80"
    >
      <Avatar initials={user.initials} />
      <div className="text-13 leading-[1.15] font-semibold">
        {user.name}
        <small className="block text-11 font-normal text-muted">{user.email}</small>
      </div>
      <ChevronRight size={14} strokeWidth={1.8} className="ml-auto" />
    </div>
  )
}
