# Step 1: Freeze Phase 2 and set up Phase 3 (Week 0)

## What we did
1. **Folder set-up.** Phase 3 has the same layout as Phase 2: `scripts/`, `docs/`, `data/raw/`, `data/processed/`, `outputs/{maps,metrics,models,presentation}`.
   - `scripts/p3.py` imports Phase 2's `common.py` and doesn't copy it, so Phase 2 and Phase 3 always use the same code.
   - `.gitignore`: Phase 3 raw and processed data stay out of git. The one exception is `data/raw/waterlogging/`, which holds our hand-made waterlogging tables.
2. **Freeze check** (`scripts/01_freeze_check.py`). It reruns the Phase 2 headline numbers and compares them with the saved Phase 2 results.
   - Phase 2's Step 9 and Step 10b scripts run unchanged.
   - Their outputs are backed up first and restored afterwards, so Phase 2's committed files are not touched. `git status` on `Phase 2/` is clean after the run.
3. **Tag:** `phase2-final` marks the Phase 2 state that Phase 3 starts from.
4. **Feedback and open decisions:** `docs/phase2_feedback.md`.
5. **Data requests:** `docs/data_requests.md` holds the log for 4 offices (Kochi Corporation, Ernakulam DDMA / KSDMA, KSREC, IMD), a draft email and the RTI fallback.

## Result: CHECKPOINT PASS (20 / 20 checks, 210 s)

| Check | Phase 2 | Rerun |
|---|---|---|
| Strict AUC 2020 / 2024 (chosen model, new year + new place) | 0.9846 / 0.9849 | 0.9846 / 0.9849 |
| Hotspots 2025 / 2030 trend / 2030 GHSL (km²) | 113.2 / 189.6 / 122.4 | same |
| Land with ≥ 5 % more water (km²) | 279.9 / 433.8 / 298.5 | same |
| Extra runoff, frequent storm / monsoon storm, 2025 (%) | 1.365 / 0.159 | same |
| Waterlogging check, 15 spots: HAND / UICA ratio percentile | 27.6 (p = 0.006) / 56.9 (p = 0.19) | same |

Every number reproduces exactly, so Phase 3 starts from a verified Phase 2. Numbers are in `outputs/metrics/step1_freeze_check.json`.

## Still to do in Week 0
- [x] D1 (accept the 0.011 cost of the monotone model) and D2 (WP1 scope): both accepted by the guide on 2 Dec 2026.
- [ ] Phase 2 review comments: the review hasn't happened yet, so add them after it.
- [ ] Data requests: on hold, since the team can't send them now. Step 2 uses public online sources only.
