/**
 * Black 30px circle with the white lightning-bolt glyph + the "scarlet" wordmark.
 *
 * The bolt is the brand mark: a sharp two-point polygon. lucide's rounded `Zap`
 * reads as a different mark at this size, so the exact glyph is drawn here.
 */
export default function Logo() {
  return (
    <div className="flex items-center gap-2.5 pl-3.5 text-15 font-semibold tracking-[0.2px]">
      <b className="grid size-[30px] place-items-center rounded-full bg-dark text-white">
        <svg viewBox="0 0 24 24" aria-hidden="true" className="size-[15px] fill-white">
          <path d="M13.5 2 4 13.5h6.5L9.5 22 20 9.5h-6.8z" />
        </svg>
      </b>
      scarlet
    </div>
  )
}