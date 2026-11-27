/** 22px-tall table header row; blanks stay blank. */
export default function TableHeaderRow({
  template,
  labels,
}: {
  template: string
  labels: string[]
}) {
  return (
    <div
      className="grid h-[22px] items-center px-3.5 text-9p5 text-thead"
      style={{ gridTemplateColumns: template }}
    >
      {labels.map((label, i) => (
        <span key={i}>{label}</span>
      ))}
    </div>
  )
}
