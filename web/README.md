# Scarlet — Overview

A pixel-accurate React/TypeScript/Tailwind build of the scarlet "Overview" dashboard,
designed on a fixed **1600 × 900** canvas.

```bash
npm install
npm run dev      # http://localhost:5173  (route "/")
npm run build    # type-check + production build
```

Fonts are self-hosted (`public/fonts/outfit-latin*.woff2`, variable 200–600) so the
page renders identically offline.

## Where things live

| Path | What |
| --- | --- |
| `src/index.css` | `@theme` design tokens: every colour, radius, shadow, font size, plus the composite backgrounds (`bg-budget`, `bg-pending`, `bg-bar`, `glass-square`) and the page gradient |
| `src/data/dashboard.ts` | All copy and dummy numbers (nav, budget, bars, wallets, payments…) |
| `src/components/` | One component per element |

### Shell
`AppShell` · `Sidebar` · `Logo` · `WorkspaceSwitcher` · `NavItem` · `NavBadge` ·
`UserCard` · `Avatar` · `MainArea` · `PageHeader` · `PillButton` · `CircleButton`

### Cards
`Card` · `SectionHeader` · `IconCircle` · `BudgetCard` (`BudgetProgress`,
`ProgressTicks`, `GlassStack`) · `StatCard` (`SegmentedMeter`) · `PendingCard`
(`WaveShape`) · `SpendingActivityCard` (`BarChart`, `Bar`, `ChartTooltip`,
`ChartYAxis`, `ChartXAxis`) · `ApprovalCard` · `AgentWalletsCard`
(`TableHeaderRow`, `AgentRow`, `AgentGlyph`) · `PaymentsCard` (`PaymentRow`) ·
`StatusBadge` · `DataRow` · `ViewAllPill` · `DotsMenu` · `gridTemplates`

Type scale lives in `src/index.css` as `--text-*` (named by px, `p` = decimal
point, e.g. `text-13p5` → 13.5px), so nothing is hard-coded per component.

## Notes on the reference

Built against `dashboard.html`. Three places where the HTML and the PNG disagree,
resolved in favour of the PNG + the written spec:

1. **`12,720` weight** — the HTML's `.budget .big span { font-weight: 500 }` leaks
   onto `.num`, rendering the hero figure at 500. The PNG shows the thin 200-weight
   numeral the spec calls for, so it is built at 200 (`font-extralight`).
2. **Status badges** — the HTML uses `<em>`, which inherits italic. The PNG and the
   spec show upright text, so badges are upright.
3. **Logo bolt** — lucide's `Zap` is rounded; the brand mark in the PNG is a sharp
   two-point bolt, so that exact glyph is inlined in `Logo.tsx`. Every other icon
   is `lucide-react` at the reference's inherited size and `stroke-width: 1.8`.

The one place the PNG differs and was *not* followed: the progress strip in the
PNG has ~48 ticks, while both the spec and `dashboard.html` specify 40 ticks
(2px wide, 3.5px gap, first 10 solid). 40 is implemented.