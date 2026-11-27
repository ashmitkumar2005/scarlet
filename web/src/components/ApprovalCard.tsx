import { useState, useEffect, useRef } from 'react'
import { AlertTriangle, ArrowRight, BarChart, ChevronLeft, ChevronRight, Users } from 'lucide-react'
import Card from './Card'
import IconCircle from './IconCircle'
import { restockAlert } from '../data/dashboard'

/** Rows 2–3, col 2 — the restock alert card. */
export default function ApprovalCard() {
  const [dismissed, setDismissed] = useState(false)
  const [reminded, setReminded] = useState(false)
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null)

  useEffect(() => {
    return () => {
      if (timerRef.current) clearTimeout(timerRef.current)
    }
  }, [])

  const handleIgnore = () => setDismissed(true)

  const handleRemind = () => {
    setReminded(true)
    if (timerRef.current) clearTimeout(timerRef.current)
    timerRef.current = setTimeout(() => setReminded(false), 300000)
  }

  if (dismissed || reminded) {
    return (
      <Card className="col-start-2 row-start-2 row-end-4 flex flex-col items-center justify-center px-4 pt-4 pb-3.5">
        <div className="text-12 text-muted">No active gaps</div>
      </Card>
    )
  }

  return (
    <Card className="col-start-2 row-start-2 row-end-4 flex flex-col px-4 pt-4 pb-3.5">
      <div className="flex items-center gap-2.5 px-1 text-13 font-medium">
        <IconCircle className="bg-iconcircle">
          <AlertTriangle size={13} strokeWidth={1.8} />
        </IconCircle>
        {restockAlert.title}
        <span className="ml-auto text-11 font-normal text-muted">{restockAlert.position}</span>
        <IconCircle size={26} className="border border-line-soft bg-panel-soft">
          <ChevronLeft size={13} strokeWidth={1.8} />
        </IconCircle>
        <IconCircle size={26} className="bg-dark text-white">
          <ChevronRight size={13} strokeWidth={1.8} />
        </IconCircle>
      </div>

      <div className="mt-3 rounded-inner bg-inner px-4 pt-3.5 pb-3">
        <div className="flex items-center gap-2.5">
          <IconCircle size={30} className="bg-approval-circle text-blue">
            <BarChart size={13} strokeWidth={1.8} />
          </IconCircle>
          <div>
            <b className="block text-13p5 leading-[1.2] font-semibold">{restockAlert.gapRow}</b>
            <small className="text-11 text-muted">{restockAlert.gapDetails}</small>
          </div>
        </div>

        <div className="mt-3 flex items-baseline gap-[7px] text-42 leading-none font-extralight tracking-[1px]">
          {restockAlert.width}
          <small className="text-14 font-light text-num-soft">{restockAlert.currency}</small>
        </div>

        <span className="mt-2.5 inline-block rounded-pill bg-chip-bg px-3 py-1 text-10p5 text-chip-ink">
          {restockAlert.chip}
        </span>

        <div className="mt-3 mb-2.5 border-t border-divider" />

        <div className="flex items-center justify-between text-11 text-muted">
          {restockAlert.detectedLabel}
          <b className="flex items-center gap-[7px] text-11p5 font-semibold text-ink">
            <Users size={11.5} strokeWidth={1.8} />
            {restockAlert.detectedTime}
          </b>
        </div>
      </div>

      <div className="mt-3.5 flex gap-3">
        <div
          role="button"
          tabIndex={0}
          onClick={handleIgnore}
          className="grid h-10 flex-1 cursor-pointer place-items-center rounded-pill bg-dark text-12p5 font-medium text-white"
        >
          {restockAlert.ignore}
        </div>
        <div
          role="button"
          tabIndex={0}
          onClick={handleRemind}
          className="grid h-10 flex-1 cursor-pointer place-items-center rounded-pill border border-line-soft bg-panel text-12p5 font-medium"
        >
          {restockAlert.remind}
        </div>
      </div>

      <div className="mt-3.5 flex items-center justify-center gap-1.5 text-12 text-blue">
        {restockAlert.viewAll} <ArrowRight size={12} strokeWidth={1.8} />
      </div>
    </Card>
  )
}
