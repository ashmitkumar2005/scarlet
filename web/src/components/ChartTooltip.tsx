/** Dark pill tooltip floating above the highlighted bar, with a rotated-square arrow. */
export default function ChartTooltip({ label }: { label: string }) {
  return (
    <span className="absolute bottom-[calc(100%+6px)] left-1/2 -translate-x-1/2 rounded-pill bg-dark px-2.5 py-1 text-10p5 font-medium whitespace-nowrap text-white not-italic">
      {label}
      <span className="absolute -bottom-[3px] left-1/2 size-[7px] -translate-x-1/2 rotate-45 rounded-[1px] bg-dark" />
    </span>
  )
}
