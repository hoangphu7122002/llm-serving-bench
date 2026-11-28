# Submission pack (due end of Fri 11/12/2026)

What the course asks for (`docs/plan/deliverables.md`), and where each item comes from in this repo.

## Mini-project (40 %)

| Item | Source | Build | File to hand in |
|---|---|---|---|
| Final report (.pdf) | `docs/report/` (LaTeX, 10 chapters) | `make -C docs/report pdf` | `docs/report/report-draft.pdf` (rename to `report.pdf`) |
| Source code | this repo | `git archive --format=zip -o source.zip origin/main` | `source.zip`, or the GitHub link |
| Mini-project slides | `docs/slides/mini-project.md` | `make -C docs/slides DECKS=mini-project` | `docs/slides/build/mini-project.pdf` |
| Mini-project video link | script: `video-script-mini-project-vi.md` (~21 min) | record, upload | link |

## Seminar: *KV Cache Management Techniques for Efficient LLM Inference*

| Item | Source | Build | File to hand in |
|---|---|---|---|
| Seminar slides (different from the mini-project deck) | `docs/slides/seminar.md` | `make -C docs/slides DECKS=seminar` | `docs/slides/build/seminar.pdf` |
| Seminar video link (different video) | script: `video-script-seminar-vi.md` (~21 min) | record, upload | link |

## Presenting while recording

- `make -C docs/slides slides-vi` builds `build/{mini-project,seminar}.notes-vi.{html,pptx}`: the same decks with the Vietnamese script as speaker notes.
- Presenter view: open the `.html` and press **P**, or open the `.pptx` in PowerPoint's Presenter View.
- English scripts (`video-script-*.md`, ~15 min) are kept as a reference.

## Raw results

Every run cited in the report and slides is on Hugging Face: dataset `hoangphu7122002ai/llm-serving-bench-runs` (one folder per run id, e.g. `20261128-9000_session43b_l40s-box-routing`). Pull one with `uv run python scripts/data/data_hub.py pull-run --session runs/<run id> --dest results`.

## Checklist

Before recording
- [ ] `git pull` on main; `make -C docs/slides slides-todo` prints no `[TBD ...]`
- [ ] Rebuild: report PDF, both slide PDFs, both notes-vi decks (commands above)
- [ ] Open both slide PDFs and look at every page (overflow, broken figures)
- [ ] Open the report PDF: contents, figure numbers, no `??` references

Recording
- [ ] Mini-project video recorded, length checked (~21 min)
- [ ] Seminar video recorded, length checked (~21 min)
- [ ] Both uploaded, links open in a private browser window (sharing = anyone with the link)

Hand-in
- [ ] `report.pdf`
- [ ] `source.zip` (or GitHub link; repo access checked for the grader)
- [ ] `mini-project.pdf` + mini-project video link
- [ ] `seminar.pdf` + seminar video link
- [ ] Submitted before the end of Fri 11/12; confirmation saved
