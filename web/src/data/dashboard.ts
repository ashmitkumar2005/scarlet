import {
  AlertTriangle,
  CircleHelp,
  Home,
  Package,
  Settings,
  Users,
  type LucideIcon,
} from 'lucide-react'

/**
 * Every string / number rendered by the Overview page.
 * Swap the values here to change the dashboard — no component changes needed.
 */

export type NavEntry = {
  label: string
  icon: LucideIcon
  active?: boolean
  badge?: string
}

export const workspace = {
  name: 'Retail Store',
}

export const user = {
  initials: 'SM',
  name: 'Store Manager',
  email: 'store@retail.com',
}

export const navPrimary: NavEntry[] = [
  { label: 'Dashboard', icon: Home, active: true },
  { label: 'Shelf Monitor', icon: Package },
  { label: 'Queue Monitor', icon: Users },
  { label: 'Alerts', icon: AlertTriangle, badge: '3' },
]

export const navSecondary: NavEntry[] = []

export const navFooter: NavEntry[] = [
  { label: 'Settings', icon: Settings },
  { label: 'Help', icon: CircleHelp },
]

export const header = {
  title: 'Overview',
  subtitle: "Your agents' spending, at a glance.",
  period: 'This month',
  primaryAction: 'Add agent',
}

export const shelfHealth = {
  label: 'Shelf Health',
  gaps: 3,
  products: 282,
  rows: 4,
  ticksTotal: 40,
  ticksFilled: 37,
}

export const queueStatus = {
  title: 'Queue Status',
  count: 0,
  total: 'in line',
  segments: 3,
  segmentsFilled: 0,
}

export const alerts = {
  title: 'Alerts',
  count: 0,
  emptyText: 'No alerts in the last hour',
  activeText: 'active alerts',
}

export type Bar = {
  /** raw value; the rendered height is value * 1.15px */
  value: number
  highlight?: boolean
}

export const queueActivity = {
  title: 'Queue Activity',
  peak: 4,
  currency: 'people',
  caption: 'Peak queue in last 30 frames',
  yLabels: ['6', '4', '2', '0'],
  bars: [0,0,0,1,1,0,2,1,0,0,1,2,3,2,1,0,1,2,4,3,2,1,0,1,2,3,2,1,0,1] as number[],
  highlightedIndex: 18,
  tooltip: '4 people \u00a0 now',
  xLabels: [
    { label: 'now-30s', left: '0%', strong: false },
    { label: 'now', left: '100%', strong: true },
  ],
}

export const restockAlert = {
  title: 'Restock Alert',
  position: '1 of 1',
  gapRow: 'Gap on Row 2',
  gapDetails: 'Shelf zone · 34 px wide',
  width: '34',
  currency: 'px',
  chip: 'Restock needed — 1.3× product width',
  detectedLabel: 'Detected',
  detectedTime: '2 min ago',
  ignore: 'Ignore',
  remind: 'Remind in 5 min',
  viewAll: 'View all gaps',
}

export type Status = 'active' | 'paused' | 'completed'

/** Which small glyph prefixes an agent's name in the tables. */
export type AgentGlyphName = 'search' | 'barchart' | 'gear'

export type WalletRow = {
  name: string
  icon: AgentGlyphName
  budget: string
  spent: string
  remaining: string
  status: Status
  statusLabel: string
}

export const recentGaps: {
  title: string
  viewAll: string
  columns: string[]
  rows: WalletRow[]
} = {
  title: 'Recent Gaps',
  viewAll: 'View all gaps',
  columns: ['', 'Row', 'Width (px)', 'Ratio', 'Status', ''],
  rows: [
    {
      name: 'Row 2',
      icon: 'search',
      budget: '34',
      spent: '1.3',
      remaining: '2 min ago',
      status: 'active',
      statusLabel: 'Open',
    },
    {
      name: 'Row 1',
      icon: 'search',
      budget: '28',
      spent: '1.1',
      remaining: '5 min ago',
      status: 'paused',
      statusLabel: 'Resolved',
    },
  ],
}

export type PaymentRecord = {
  date: string
  agent: string
  icon: AgentGlyphName
  description: string
  amount: string
  status: Status
  statusLabel: string
}

export const queueHistory: {
  title: string
  viewAll: string
  columns: string[]
  rows: PaymentRecord[]
} = {
  title: 'Queue History',
  viewAll: 'View all history',
  columns: ['Time', 'Queue', 'Description', 'Wait (min)', 'Status', ''],
  rows: [
    { date: '11:30:05', agent: 'Queue', icon: 'search', description: '0 people', amount: '0.0', status: 'completed', statusLabel: 'Clear' },
    { date: '11:30:03', agent: 'Queue', icon: 'search', description: '1 person', amount: '0.1', status: 'active', statusLabel: 'Normal' },
    { date: '11:30:01', agent: 'Queue', icon: 'search', description: '4 people', amount: '1.0', status: 'paused', statusLabel: 'Building' },
  ],
}
