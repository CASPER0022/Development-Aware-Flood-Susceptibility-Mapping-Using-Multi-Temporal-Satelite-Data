# Phase 2 feedback and how Phase 3 answers it (Step 1.1)

Write down every comment from the Phase 2 review and from ma'am, then add one line on how Phase 3 handles it. Update this file after each meeting.

*The Phase 2 review has not happened yet (as of 2 Dec 2026). Add the panel's comments here after it.*

## Review / guide comments

| # | Date | Who | Comment | How Phase 3 handles it | Status |
|---|---|---|---|---|---|
| 1 | | Guide | *(add)* | | open |
| 2 | | Panel | *(add)* | | open |

## Open decisions (decide in Week 0)

**D1. Accept the 9.0b accuracy cost?**
- The monotone ("paving can never make a place safer") model loses **0.011 strict AUC**. The plan's tolerance was 0.01.
- In return, developed cells wrongly shown as "safer" drop from **94 % to 0 %**.
- Proposal: **accept it**. The model is still 0.97+ on the strict test, and a model that says paving reduces flood risk can't be used for development scenarios.
- **Decision: accepted by the guide (2 Dec 2026).** The scenario model is the monotone one.

**D2. WP1 scope (Phase 3, Steps 2–7)**
- Proposal: collect waterlogging reports from **public sources only** (news, official press releases, social posts with a date and a place). Treat Corporation, KSDMA and IMD data as a bonus if it arrives.
- Target: **≥ 150 dated spots over ≥ 6 rain events**. Fall back to ≥ 100 spots if collection is slow, and decide at the Step 3 checkpoint.
- Radar urban detection (Step 3) is a test. If it fails, we report it and continue with the reports alone.
- **Decision: accepted by the guide (2 Dec 2026).** Official requests are on hold because the team can't send them right now, so Step 2 uses **public online sources only**, collected by script and web search.

## Carried over from Phase 2 (already agreed)
- The title stays "development-aware". Phase 2 shows the effect through physics (Step 9) but not in observed flood maps (Step 10). Phase 3 WP1 must prove or honestly disprove it with waterlogging data, and the report framing follows the Step 7 verdict.
- No U-Net unless WP1 gives several hundred urban labels.
- Limitations L1–L14 (`Phase 2/docs/phase2_limitations.md`) are the to-do list. The plan's Step 0 table maps each one to a Phase 3 step.
