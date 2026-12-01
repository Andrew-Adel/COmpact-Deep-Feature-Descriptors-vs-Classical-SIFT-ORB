# Milestone Reports

This directory contains the M2 progress report, M3 final report, their shared
BibTeX bibliography, and local copies of the figures used by the reports.

## Compile

The reports use `pdflatex`, BibTeX, and `unsrtnat`. From this directory, compile
each report with:

```powershell
latexmk -pdf -interaction=nonstopmode -halt-on-error milestone2_report.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error milestone3_report.tex
```

`latexmk` runs the required LaTeX/BibTeX passes. If it is unavailable, run
`pdflatex`, `bibtex`, and `pdflatex` twice for each document. The generated PDFs
are kept beside their `.tex` sources.

## Source data and scope

- `milestone2_report.tex` uses development-split evaluation and benchmark
  outputs only. Its development files are:
  - `../results/xfeat/dev/summary.csv` and
    `../results/xfeat/dev/metadata.json`
  - `../results/sift/dev/summary.csv` and
    `../results/sift/dev/metadata.json`
  - `../results/orb/dev/summary.csv` and
    `../results/orb/dev/metadata.json`
  - `../results/benchmarking/xfeat/xfeat_extraction_summary.csv`,
    `xfeat_matching_summary.csv`, and `xfeat_benchmark_metadata.json`
  - `../results/benchmarking/sift/dev/` and
    `../results/benchmarking/orb/dev/` extraction/matching summaries and
    metadata
- `milestone3_report.tex` uses the manifest-defined held-out test split and
  the unified persisted comparison at `../results/comparison/test/`, with
  supporting evaluation, benchmark, and metadata records under the
  corresponding `../results/{xfeat,sift,orb}/test/` and
  `../results/benchmarking/{xfeat,sift,orb}/test/` directories.
- Figure copies in `figures/` do not alter the original project result files.
- The exact submission date and student-level work allocation are not
  established by repository records. The reports mark these as editable
  fields rather than guessing.

The reports are documentation deliverables. Their preparation does not run
feature extraction, matching, benchmarking, or homography evaluation. No
dataset license statement was found in the repository, so none is asserted.
