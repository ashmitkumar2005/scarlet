import type { ReactNode } from 'react'

/** 36px circle button with the heavy dark ring (page header "+"). */
export default function CircleButton({ children }: { children: ReactNode }) {
  return (
    <div
      role="button"
      tabIndex={0}
      className="grid size-9 cursor-pointer place-items-center rounded-full border-[2.5px] border-dark bg-white text-15 transition-colors duration-150 hover:bg-gray-50"
    >
      {children}
    </div>
  )
}
