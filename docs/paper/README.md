# Draft paper

## Current draft: Proc IMechE Part B special issue

**A measurement digital twin for risk-directed, collaborative inspection planning in large-volume
aerospace metrology** — Tierney and Maropoulos, drafted November 2026 for Proceedings of the IMechE,
Part B: Journal of Engineering Manufacture, special issue "Digital Twin and Edge Integration for
Industrial Process Optimization" (topic: Human-Machine Collaborative Twins for Intelligent Manufacturing
Decision-Making; submissions 1 January to 31 August 2027). Editable document:
https://claude.ai/artifact/FtGdLkHDq259vprXthPuDu (export to Word, PDF or Markdown from there).
`tierney_maropoulos_partb_draft.docx` is a Word export of it (30 Nov 2026): equations converted to native
Word equations with pandoc, the document app's header and chart provenance captions removed.

It **replaces** the earlier draft below (same chain, same cell), retargeted and rerun under the current
planning defaults; the two must not both be submitted. The industrial partners are anonymised and every
industrial comparison (Section 8, steps V1-V6) is a placeholder. The journal's author guidelines have not
yet been checked against the draft.

Every number comes from these files, all from the NPL tracker model in consider mode
(`--tracker npl_residual`):

| Paper | File | Command |
|---|---|---|
| §7.1-7.3, Fig. 2, Tables 4-5 (stress prior) | `results/cell_results_datum_npl_residual.json` | `python -m viz.run_cell_experiment --frame datum --tracker npl_residual` |
| same, typical prior | `results/cell_results_datum_npl_residual_typical.json` | `... --marginal-process typical` |
| §7.1 (no reference network) | `results/cell_results_datum_no_network_npl_residual.json` | `... --no-network` |
| §7.5, Fig. 4 | `results/cell_sensitivity_baseline_..._residual_offset_10um_npl_residual.json` | `python -m viz.run_cell_sensitivity --tracker npl_residual --cases baseline floor_1um floor_2um floor_4um tol_25um tol_100um centred_marginal centred_cpk1 residual_offset_10um` |
| §7.4, Table 6, Fig. 3 | `results/partb_review_{typical,stress}{.txt,_comparison.json,_plan_view.png}` | `python -m viz.review_plans factory --demo --tracker-model npl_residual --marginal-process {typical,stress} --counterparts --maxiter 150 --popsize 25 --seed 0 --verify-trials 3000 --explain --no-log` |
| Tables in §7 | (printed from the files above) | `python -m viz.summarise_cell_results <files> --no-network <file> --sensitivity <file>` |
| §5 verification | `docs/step1_laser_tracker_physics.md`, `docs/step1b_npl_geometric_model.md`, `docs/plan_review.md` | the test suite |

About 2.5 hours on 4 cores for the cell runs, 30 minutes for the two reviews.

References: 74, numbered by first citation in the document itself; most were found through the Consensus
search connector and rest on their abstracts. Volumes, pages, DOIs and full author lists still need
completing, and each source should be read in full before submission.

## Earlier draft (superseded)

**A measurement digital twin for large-volume metrology planning: from station pose to
conformity decision risk** — draft manuscript, kept as an editable document:
https://claude.ai/artifact/MLSdDrFc4VV8bzJLY2RsfU (export to Word, PDF or Markdown from there).

* `measurement_digital_twin_draft.pdf` is a typeset export of that document (13 pages, A4).
* Every number in it comes from this repository, computed with the **sensor-noise-only** tracker
  (the planning default before 27 Nov 2026): `docs/cell_experiment.md` gives the runs,
  `results/cell_results_datum.json`, `cell_results_datum_no_network.json` and
  `cell_sensitivity.json` the data, `python -m viz.make_paper_figures` the figures
  (`results/paper_fig1..7`).
* `references.md` is the numbered reference list; `reference_notes.md` records where each
  entry came from. Volume, pages and DOI still need completing from the publisher pages,
  and each source should be read in full before submission: the draft relies on abstracts
  for the related-work statements.
* The cell and all process data are synthetic placeholders; the paper says so.
