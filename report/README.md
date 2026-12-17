# Report (official CS495 template)

The final report, written in the official Overleaf template (`CS495_Final_Project_Report_Template`): its
`main.tex` structure, `preamble.tex` and logo, with our content. `main.pdf` is the compiled report.

## What is here

```
main.tex          the template: title page, Declaration & Contribution Statement, table of contents, sections, references
preamble.tex      the template's preamble, unchanged (12 pt, 1.5 spacing, biblatex IEEE style with biber)
reference.bib     the template's example entry + our 23 references (only cited ones are printed)
images/           the MedTech logo of the template
sections/         one file per template section:
  1_introduction.tex   context, task, solution, outline (+ teaser figure)
  2_background.tex     key concepts, related work, dataset (incl. ethics and bias), evaluation metrics with formulas
  3_methodology.tex    pipeline, models and losses, training strategy (4 rounds), experimental setup
  4_results.tex        quantitative results (rounds 1-4, noise choice), qualitative results, critical discussion
  5_conclusion.tex     findings, what worked, contribution, validity threats, future directions
tables/           LaTeX tables GENERATED from the result files by make_tables.py (do not edit by hand)
figures/          figures used by the report (+ extra ones for the slides, see below)
make_tables.py    rebuilds tables/ from runs/results, runs/r3/results, runs/r4/results
make_figures.py   rebuilds the report's own figures (teaser, pipeline, architecture, noise choice, realistic damage,
                  round-4 versions); needs the Places365 photos and the models
long_draft/       the earlier 14-page draft in a plain layout (kept for reference, not compiled any more)
```

## Before printing (3 copies) and uploading the PDF to Moodle

1. **Fill the red TODOs** in `main.tex`: each member's contribution percentage and tasks (Declaration page).
2. Check the page count against the 8-10 pages of the guidelines (see "Length" below).
3. Compile: `latexmk -pdf main.tex` (MiKTeX or TeX Live with biber), or upload this folder to Overleaf.

## Length

The body is exactly 10 pages (PDF pages 4-13: introduction 1, background 2, methodology 2, results 4,
conclusion 1); references follow. Each section starts on a new page, so a few added lines can push a section onto
an extra page: check the count after any edit. If something must go, cut in this order: the interface screenshot
(the interface is shown live), the damage-types figure, and the related-work paragraph.

Packages beyond a basic LaTeX install: `microtype` and `cm-super` (MiKTeX asks to install them on first compile).

## Regenerating

```bash
python report/make_tables.py                                   # after any new result file
python report/make_figures.py --images path/to/val_256 --cache path/to/cache   # needs the Places365 photos
cd report && latexmk -pdf main.tex
```

## Extra figures for the slides (not in the report)

`figures/training_batch.png`, `curves_round1..4.png`, `versions.png`, `noise_choice.png`, `realistic_damage.png`,
`round4_colour.png`, `colour_weights.png`, `real_campo.png`, `round3_real_campo.png`, `interface_versions.png`.
