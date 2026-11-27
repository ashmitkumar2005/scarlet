# AI276 — On-Device Retail Store Intelligence Platform

**Course:** CSE276 – Artificial Intelligence Foundations (Section K3P25OR)
**Group:** G25 — Aastha Kumari (12508826), Ashmit Kumar (12505327)
**Assessment:** CA-1 Groups and Projects
**Inspired by:** Smart India Hackathon 2026 — PS ID SIH26179 (Qualcomm Inc.)

An on-device retail intelligence platform that detects shelf gaps and estimates
queue length **without sending any images to the cloud**. Built for neighbourhood
stores with poor connectivity: privacy-preserving, runs on constrained hardware,
reports mAP (shelf gaps), queue-count MAE, and FPS together.

---

## Repository layout

```
AI276/
├── web/                      # Scarlet — React + TS + Tailwind dashboard (the UI)
│   ├── src/
│   │   ├── components/       # one component per element (Sidebar, BudgetCard, …)
│   │   ├── data/dashboard.ts # all mock data
│   │   └── index.css         # design tokens (@theme) + page gradient
│   ├── public/fonts/         # self-hosted Outfit (200–600)
│   └── README.md             # dashboard-specific notes
├── retail-intelligence/      # Python: detector, metrics, configs, notebooks
│   ├── src/                  # model + pipeline code
│   ├── configs/              # default / device_dev / device_pi5
│   ├── notebooks/            # data exploration, gap synthesis, error analysis
│   ├── docs/                 # architecture, datasets, metrics, privacy, runbook
│   ├── results/              # eval JSON (cloud fp32, forecast fp32, demo summary)
│   ├── scripts/              # helper scripts
│   └── tests/
├── dashboard.html            # working reference (CSS source of truth)
├── dashboard.png             # visual reference
└── Project.md                # course / group / problem statement
```

---

## Web dashboard (`web/`)

React + TypeScript + Tailwind CSS + lucide-react. Fixed 1600×900 canvas, scales to
fit the viewport.

```bash
cd web
npm install
npm run dev       # http://localhost:5173  (route "/")
npm run build     # type-check + production build
```

Self-hosted Outfit font (200–600) in `public/fonts/`, so it renders offline.
All design tokens (colours, radii, shadows, type scale) live in `src/index.css`
under `@theme`; all copy/numbers are in `src/data/dashboard.ts`.

---

## Retail intelligence (`retail-intelligence/`)

Python project (see `retail-intelligence/README.md` and `docs/RUNBOOK.md`).

```bash
cd retail-intelligence
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock.txt
# see docs/RUNBOOK.md for training / eval / on-device steps
```

Key docs:
- `docs/ARCHITECTURE.md` — system design
- `docs/DATASETS.md` — data sources (SKU-110K etc.)
- `docs/METRICS.md` — mAP, queue MAE, FPS reporting
- `docs/PRIVACY.md` — on-device, no image upload
- `docs/RESULTS.md` — latest eval numbers

---

## Objectives (what is assessed)

1. On-device analytics platform reporting shelf gaps and queue length with no
   image leaving the device.
2. A detector running on constrained hardware with throughput + accuracy reported.
3. mAP for shelf gaps, queue-count MAE, FPS. Baseline: cloud-scale model.
   Deliverable: store dashboard with live shelf + queue panel.

Optional extension: stock-out prediction from observed shelf trends.

---

## License

Academic project — CSE276 CA-1.
EOF
echo "written"