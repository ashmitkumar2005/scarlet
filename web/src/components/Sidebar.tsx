import { useLayoutEffect, useRef, useState } from 'react'
import Logo from './Logo'
import WorkspaceSwitcher from './WorkspaceSwitcher'
import NavItem from './NavItem'
import UserCard from './UserCard'
import { navFooter, navPrimary, navSecondary } from '../data/dashboard'

/**
 * 300px fixed sidebar: logo, workspace switcher, nav, spacer, footer links, user card.
 *
 * The active (highlighted) nav pill is tracked here so clicking any item moves it.
 * A single shared indicator element slides between items.
 */
export default function Sidebar() {
  const [active, setActive] = useState('Dashboard')
  const asideRef = useRef<HTMLElement>(null)
  const [indicator, setIndicator] = useState({ top: 0, height: 40, ready: false })

  const measure = () => {
    const aside = asideRef.current
    if (!aside) return
    const el = aside.querySelector(
      `[data-nav-label="${CSS.escape(active)}"]`,
    ) as HTMLElement | null
    if (!el) return
    // getBoundingClientRect() returns viewport (scaled) coords, but the
    // indicator is positioned in canvas (unscaled) coords, so divide out
    // the canvas scale factor.
    const scale = Math.min(window.innerWidth / 1600, window.innerHeight / 900)
    const a = aside.getBoundingClientRect()
    const e = el.getBoundingClientRect()
    setIndicator({
      top: (e.top - a.top) / scale,
      height: e.height / scale,
      ready: true,
    })
  }

  useLayoutEffect(() => {
    measure()
    const onResize = () => measure()
    window.addEventListener('resize', onResize)
    return () => window.removeEventListener('resize', onResize)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [active])

  return (
    <aside
      ref={asideRef}
      className="relative flex w-[300px] flex-col bg-side px-[22px] pt-[26px] pb-5"
    >
      {indicator.ready && (
        <div
          className="pointer-events-none absolute left-[22px] z-0 rounded-pill bg-dark"
          style={{
            top: indicator.top,
            height: indicator.height,
            width: 'calc(100% - 44px)',
            transition: 'top 0.25s ease, height 0.25s ease',
          }}
        />
      )}

      <div className="relative z-10">
        <Logo />
        <WorkspaceSwitcher />
      </div>

      <nav className="relative z-10 flex flex-col gap-1.5">
        {navPrimary.map((item) => (
          <NavItem
            key={item.label}
            {...item}
            active={item.label === active}
            onSelect={setActive}
          />
        ))}
        <div className="h-3" />
        {navSecondary.map((item) => (
          <NavItem
            key={item.label}
            {...item}
            active={item.label === active}
            onSelect={setActive}
          />
        ))}
      </nav>

      <div className="flex-1" />

      <div className="relative z-10 flex flex-col">
        {navFooter.map((item) => (
          <NavItem
            key={item.label}
            {...item}
            size="sm"
            active={item.label === active}
            onSelect={setActive}
          />
        ))}
        <UserCard />
      </div>
    </aside>
  )
}