# Final report (LaTeX)

Plan: `docs/plan/deliverables.md`. Setup copied from the servant-thesis reports (XeLaTeX, latexmk, biblatex, BK report class).

## Build

```
cd report
make pdf       # -> build/main.pdf (needs latexmk, xelatex, biber)
make overleaf  # -> build/report-overleaf.zip, figures copied in; set compiler to XeLaTeX on Overleaf
make clean
```

Layout: `main.tex`, `chapters/NN-name.tex` (10 chapters + `appendix.tex`), `common/` (class `bk-report.sty`, `macros.tex`, `abbreviations.tex`, `references.bib`, `logo-bk.png`), `figures/`.
Chapters are `\section`s (article class), as in servant-thesis. Unknown fields on the cover are marked `TODO` in `main.tex`.

The logo is the HCMUT (university) logo, used on the cover and header as in servant-thesis. It is the only logo allowed.

## Add a figure

1. Save the PNG as `figures/fig-chNN-name.png` (NN = chapter number, e.g. `fig-ch03-requests-per-hour.png`).
2. In the chapter: `\fig{fig-ch03-requests-per-hour.png}{0.9\linewidth}{Caption, with the source.}{fig:ch03-requests-per-hour}`
3. Before the figure exists, use `\todofig{what it will show}`. Replace it when the file is ready.
4. Cite figures in the text with `Figure~\ref{...}`. Every figure is explained in a sentence or two.

## Figure policy

Target 60-80 figures in the whole report (servant-thesis TT1/TT2: 23 figures in 57 and 84 pages). Roughly 6-8 per chapter. Plots come from scripts in the repo and are re-creatable; keep the script path in the caption or in appendix A. Diagrams: shell-style or clean boxes, readable without colour.

## Writing rules

- English. Every concept is explained the first time it appears, before it is used.
- After each table: a worked number (one row computed by hand) and a short "Reading" paragraph saying what the table shows.
- Every number has a source: a repo note (cite as `docs/notes/NN`, e.g. `docs/notes/40`), a result file, or a reference in `common/references.bib`. No source, no number.
- Uncertain claims are removed or marked `\todo{...}`. Add only references you have checked (authors, title, year, venue or arXiv id).
- No logo, name or brand of any company. Product and framework names (vLLM, SGLang) are fine as plain text.
- ASCII in source files, except the student name.
- A chapter is done when it has been fact-checked against the notes and primary sources.
