
## 2026-11-16 — scripted-bot game lengths (to pick truncation)

Truncation 1500, 256 maps × 2 seats = 512 games per pairing, default mountain density.
"Decided by T" = share of all 512 games won by someone by tick T. Script: one-off, not in the repo.

| board | cities | generals ≥ | pairing | drawn at 1500 | decisive length p50 / p90 / p99 | decided by T=300 / 500 / 800 |
|---|---|---|---|---|---|---|
| 8×8 | 0–1 | 6 | random v expander | 0.00 | 248 / 485 / 736 | 0.63 / 0.91 / 1.00 |
| 8×8 | 0–1 | 6 | expander v hunter | 0.00 | 175 / 573 / 978 | 0.63 / 0.84 / 0.96 |
| 8×8 | 0–1 | 6 | expander v harvester | 0.00 | 169 / 572 / 958 | 0.63 / 0.84 / 0.97 |
| 8×8 | 0–1 | 6 | hunter v harvester | 0.37 | 312 / 453 / 734 | 0.17 / 0.59 / 0.63 |
| 8×8 | 2–4 | 6 | random v expander | 0.00 | 235 / 472 / 657 | 0.66 / 0.93 / 1.00 |
| 8×8 | 2–4 | 6 | expander v hunter | 0.00 | 156 / 583 / 873 | 0.65 / 0.83 / 0.97 |
| 8×8 | 2–4 | 6 | expander v harvester | 0.00 | 156 / 571 / 873 | 0.66 / 0.85 / 0.98 |
| 8×8 | 2–4 | 6 | hunter v harvester | 0.26 | 312 / 437 / 709 | 0.22 / 0.70 / 0.74 |
| 10×10 | 4–6 | 8 | random v expander | 0.00 | 379 / 710 / 906 | 0.35 / 0.70 / 0.96 |
| 10×10 | 4–6 | 8 | expander v hunter | 0.00 | 251 / 745 / 1207 | 0.54 / 0.74 / 0.92 |
| 10×10 | 4–6 | 8 | expander v harvester | 0.00 | 242 / 745 / 1152 | 0.55 / 0.74 / 0.92 |
| 10×10 | 4–6 | 8 | hunter v harvester | 0.26 | 365 / 607 / 829 | 0.14 / 0.59 / 0.72 |

Most draws in the tables above come from truncation being too short; only Hunter vs Harvester truly stalemates.
Chosen truncation: 800 at 8×8, 1200 at 10×10 (decision 2 in `RLAGENT_ARCH_PROPOSAL.md`).
