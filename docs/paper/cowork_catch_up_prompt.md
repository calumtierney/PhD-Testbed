I'm Calum Tierney (PhD, School of Mechanical and Aerospace Engineering, Queen's University Belfast; supervisor Prof. Paul Maropoulos). Please get up to speed on a journal paper I've drafted with Claude Code, then help me finish it. Everything you need is below; ask me before assuming anything that isn't.

## The paper

**Title:** A measurement digital twin for risk-directed, collaborative inspection planning in large-volume aerospace metrology
**Authors:** Calum Tierney and Paul Maropoulos (QUB). Corresponding author: me.
**Target:** Proceedings of the IMechE, Part B: Journal of Engineering Manufacture (Sage), special issue "Digital Twin and Edge Integration for Industrial Process Optimization", topic "Human-Machine Collaborative Twins for Intelligent Manufacturing Decision-Making". Submission window 1 Jan to 31 Aug 2027; decisions 30 Nov 2027.

**Where it lives**
- Master copy (editable doc, edit here first): https://claude.ai/artifact/FtGdLkHDq259vprXthPuDu
- Submission files (Word), rebuilt from the doc's Word export: `docs/paper/tierney_maropoulos_partb_manuscript.docx` (no author names) and `docs/paper/tierney_maropoulos_partb_title_page.docx`, in GitHub repo `calumtierney/PhD-Testbed`, branch `feature/plan-review` (not yet merged to `main`). Rebuild with `python docs/paper/make_submission_docx.py <export>` (needs pandoc).
- `docs/paper/README.md` in that branch lists the command and result file behind every number in the paper.
- An earlier draft (https://claude.ai/artifact/MLSdDrFc4VV8bzJLY2RsfU, "A measurement digital twin for large-volume metrology planning") is **superseded**: same work, retargeted. Never submit both (duplicate publication).

## What the paper says

A measurement digital twin carries a full covariance matrix from a laser tracker station through visibility (range, incidence, ray-cast occlusion), an instrument model (Hughes et al. 2011 sensor noise plus the NPL 16-parameter geometric model as shared errors, "consider mode"), a bundle adjustment with reference nests, the uncertainty of each toleranced characteristic in the part's datum frame, to JCGM 106 false-accept/false-reject risk. The optimiser (differential evolution) is held fixed; only the objective changes: A0 (covariance trace, the literature's A-optimal criterion), A1 (sum of uncertainties along tolerances), T (worst test uncertainty ratio), C (expected wrong decisions). Case study: a synthetic 15 m part in a factory cell with a station track and 28 reference nests; every dimension and process prior is a placeholder. Two marginal-process priors with the same Cpk 1.33: "stress" (+38 µm, σ 3 µm) and "typical" (+10 µm, σ 10 µm).

**Headline results (all from simulation; NPL tracker model):**
- The reference network lowers risk 38-145 times; two stations with it beat six without.
- With the network, planning for risk (C) reaches each risk level with one station fewer than A1 or T, and up to four fewer than A0, under both priors. At equal station count C's risk is 1.6-3.0x lower than A1's (stress) and 1.2-1.5x (typical). The gap narrows with a placement-irreducible uncertainty floor (1.1-1.7x at 4 µm) but stayed above 1 in all nine sensitivity cases.
- Process knowledge matters as much as the plan: with 3-5 builds of evidence a 4-station risk plan plus conformance-probability rule removes 63-92% of wrong decisions; with a process known exactly, simple acceptance can make more wrong decisions than not measuring.
- Plan review: a synthetic evenly-spaced stand-in plan (not an engineer's plan; labelled so) carries 24-127x the risk of the twin's 4-station plans; all 30 independent checks per review passed (whole-chain Monte Carlo reproduces uncertainties to 0.97-1.02).
- Section 8 is an industrial validation protocol (V1-V6) with every result a placeholder.

## Decisions already made (don't reopen without asking me)
- Partners are anonymised: "an aerospace structures manufacturer" (GKN Aerospace) and "an advanced manufacturing research centre" (AMIC), until they approve being named.
- No edge-computing claim: the twin runs on a workstation and is updated by files; a live edge link is future work only (cites Kondo 2024, Kang 2024, Qi 2019). The paper fits the call through the human-machine collaboration topic: the twin proposes, compares and explains; the engineer decides and signs off.
- Every number must trace to a result file; never invent a reference, value or citation detail. Placeholders are marked [Placeholder: ...].

## Where it stands against the Part B guidelines
- Original Research Article, 5000-7000 words, up to 10 illustrations: main text 6,526 words (7,545 if tables and captions count; the guidelines don't say), 4 figures + 6 tables (+ notation table in Appendix 1).
- Abstract 198 words (limit 150-200); 7 keywords (min 4); Sage Vancouver numbered references (74, numbered by first citation); Statements and Declarations section present; separate title page; Word file with native equations.

## Open items, roughly in order
1. **Generative-AI disclosure:** Sage's policy requires it; there is a placeholder in the Acknowledgements. Check the policy's exact wording and write the statement (an AI assistant was used for drafting text, literature search and analysis code; the authors checked everything and take responsibility).
2. **References:** most give only the first author, and volumes, pages and DOIs are missing; complete them in Sage Vancouver format from the publisher pages. The related-work claims rest on abstracts, so each source should be read in full and the claims checked.
3. **Placeholders:** funding statement, data availability statement, corresponding-author contact, ORCID iDs, acknowledgements, conflict-of-interest confirmation, and the Cpk 2.0 / 1.33 capability levels (to confirm or cite).
4. **Cover letter** (required): why the paper suits the special issue (human-machine collaborative twin for inspection-process decisions), and that it is not under consideration elsewhere.
5. **Word count:** if tables count, trim ~550 words (Conclusions and Related work are the easiest cuts).
6. **Industrial validation before 31 Aug 2027:** the most feasible placeholders to fill with partner data are V1 (network test of their tracker), V3 (repeat measurements of one plan) and V5 (one real engineer's plan reviewed against the twin's). Real data would strengthen the paper a lot.
7. Merge `feature/plan-review` to `main` when I'm ready.

Start by reading the doc at the link above (and the repo README if you can reach it), then tell me in a few lines what you see as the most important gaps and propose an order of work. Don't change the doc until I say so.
