import { useEffect, useState } from 'react'
import AppShell from './components/AppShell'
import Sidebar from './components/Sidebar'
import MainArea from './components/MainArea'

const CANVAS_W = 1600
const CANVAS_H = 900

/**
 * Route "/" — the Overview page.
 *
 * The 1600x900 design canvas is letterboxed to the viewport. Scale is computed
 * in JS (not CSS min()) so it works across browsers and updates on resize.
 */
export default function App() {
  const [scale, setScale] = useState(1)

  useEffect(() => {
    const update = () => {
      const s = Math.min(window.innerWidth / CANVAS_W, window.innerHeight / CANVAS_H)
      setScale(s > 0 ? s : 1)
    }
    update()
    window.addEventListener('resize', update)
    return () => window.removeEventListener('resize', update)
  }, [])

  return (
    <div
      className="canvas-viewport"
      style={{ background: '#eaf1f9' }}
    >
      <div
        className="canvas"
        style={{
          transform: `scale(${scale})`,
          transformOrigin: 'center center',
        }}
      >
        <AppShell>
          <Sidebar />
          <MainArea />
        </AppShell>
      </div>
    </div>
  )
}
