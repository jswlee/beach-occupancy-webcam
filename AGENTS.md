# Beach Occupancy Webcam — project notes

## Writing style preferences (PAPER.md)

- No em dashes (—) unless strictly necessary; use commas, parentheses, semicolons, or sentence splits instead. En dashes in ranges are fine.
- Figure references: never "Figure X shows…" — state the substantive claim and cite parenthetically, e.g. "water use rises with temperature (Figure 10)". Figures must be numbered in order of first prose mention.
- Tables are numbered with a descriptive caption line above the table.
- Use plain words instead of symbols in prose: "about/roughly/around" not ≈ or ~.
- No references to the companion notebook or code repository in the paper text.
- Do not mention frozen/stuck webcam frames beyond generic "data gaps" language. Do not mention the camera move except that training images are not all strictly from the same vantage point.
- Nothing in the paper should claim anything about locals vs. tourists (the visitor census cannot see residents).

## Verification

- Paper consistency checks are ad-hoc python: grep for stale numbers after any regeneration.
- Notebook: `jupyter nbconvert --to notebook --execute --inplace analysis/beach_capacity_analysis.ipynb` — requires the external drive `/Volumes/T7 Shield` mounted for the hotspot section (raw frames at `/Volumes/T7 Shield/Kaanapali`). Full execution takes several minutes (the whole-box density splat loop is the bottleneck).
- After re-executing the notebook, copy regenerated figures from `analysis/out/` to `figures/` (except CSVs); `hotspots_by_time_of_day.png` writes directly to `figures/`.

## Data notes

- Analysis corpus is post-camera-move frames only (Jan 27 – Oct 19, 2026): 10,815 day frames, 254,133 detections. The notebook filters at load time in cell 3.
- May 2026 is 71% missing (9 of 31 days in two clusters) — excluded from monthly visitor-census analysis.
- DBEDT visitor workbooks parse from `data/external/DBEDT/*.xlsx` (Island sheet); cleaned extract at `data/external/maui_visitor_stats.csv`.
