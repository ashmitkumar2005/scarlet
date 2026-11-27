import type { ReactNode } from 'react'

/** 34px frosted row pill shared by both tables. */
export default function DataRow({
  template,
  children,
}: {
  template: string
  children: ReactNode
}) {
  return (
    <div
      className="mb-[5px] grid h-[34px] items-center rounded-pill bg-row px-3.5 text-12"
      style={{ gridTemplateColumns: template }}
    >
      {children}
    </div>
  )
}
