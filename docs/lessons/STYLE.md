# Writing style for lessons

Base: [`report/STYLE.md`](../../report/STYLE.md). Read it first. Its rules on claims, sentences, structure and numbers apply here. This file changes or adds the following.

## Differences from the report

- **Voice is "we", past tense for what we did.** The reader is an engineer new to the repo, so define a term on first use in one clause. Do not assume Chapter 1.
- **Markdown, not LaTeX.** Write numbers as 1,518 and `353 MB`; layouts as `1 x L4`.
- **Numbered sections** `1`, `1.1`. ASCII diagrams in fenced blocks, kept under 80 columns.
- **Short code** with `file:line` above it. Show a command only when the reader can run it.
- **Tell failures plainly.** Say what broke, what it cost, and what we do not know.

## Added rules

1. **Every paragraph has a concrete number or example.** No paragraph that only argues.
2. **Real repo numbers only.** If a figure is not in `docs/reports/results-slo-table.md`, a note or the CHANGELOG, do not use it. Never invent a detail, a run, a quote or a cause.
3. **Label the kind of number:** measured, computed from a config, or assumed. A computed number says how: "144 KiB per token = 36 layers x 8 KV heads x 128 x 2 x 2 bytes (computed)".
4. **Two numbers are compared only when the setup matches.** If think time, seeds or hardware differ, say so before the comparison.
5. **Mark the mechanism** as shown by evidence or as "our reading".
6. **Limits, Reproduce and Sources sections are required** (the script checks the headings). The closing line is fixed.
7. **Vietnamese box "Học nhanh"**: 5-7 lines, plain words, one point and one number per line.

## Prose that sounds machine-written

The reviewer flags these. Fix them before asking for review:

- the same shape in every section (table, bold "Reading.", bold "Worked example.");
- "X, not Y" more than once per section;
- empty words: honest, clearly, it is worth noting, in conclusion, delve, landscape, crucial;
- three-item lists and three-part sentences used for rhythm;
- a closing sentence that restates the paragraph;
- bullets that split one argument into fragments.

## Privacy

Strip account and workspace names, keys, proxy keys, cloud account ids, e-mail addresses, absolute home paths, and course context (university, lab, grades, deadlines). Keep numbers, engine and model names, configs and costs. `scripts/lessons_check.py` catches the mechanical cases; it does not replace reading.

## Escapes for the number check

- `<!-- src: path/to/file -->` on a line: also search that file (it must exist).
- `<!-- calc: 600 / 9 = 67 -->`: accept 67 if the arithmetic holds to the shown decimals.
