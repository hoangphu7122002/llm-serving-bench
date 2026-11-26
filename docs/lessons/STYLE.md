# Writing style for lessons

Base: [`docs/report/STYLE.md`](../report/STYLE.md). Read it first. Its rules on claims, sentences, structure and numbers apply here. This file changes or adds the following.

## Differences from the report

- **Voice is "we", past tense for what we did.** The reader is an engineer new to the repo, so define a term on first use in one clause. Do not assume Chapter 1.
- **Markdown, not LaTeX.** Write numbers as 1,518 and `353 MB`; layouts as `1 x L4`.
- **Numbered sections** `1`, `1.1`. Charts are PNG, drawn with code (see Figures); ASCII only for a tiny layout a chart cannot show.
- **Code is generic and self-contained.** The repo is private, so readers cannot open it: no `file:line`, no repo paths, no run ids or Step numbers in the body. Show pseudocode, a 10-30 line script, or one shell command with flags that the reader can adapt to their own server (vLLM, SGLang, TRT-LLM). For an experiment, show the method: the load generator loop, the metric, the config knob. Say "a custom script is needed" when it is.
- **Open with "Key results"** (3-5 lines or a small table, numbers only), then the story. Results first, then only what the reader needs to trust them.
- **Short.** Series and concept posts at most 1,500 words, fieldnotes and methods at most 800 (the script counts; code blocks, Reproduce and Sources are free). Prefer a table or a figure to a paragraph.
- **One language: English.** No Vietnamese box.
- **Self-contained.** The repo stays private, so no visible text may depend on it, Reproduce and Sources included: no link to a repo file, no `file:line`, no repo path, no Note, CHANGELOG Step, report chapter, `make` target, figure script name, run folder or run id (`session 4`, `run 24a`). Keep the numbers.
- **Reproduce** is what a reader can run without the repo: generic vLLM, SGLang or TRT-LLM commands with the flags and versions that matter (for example TensorRT-LLM 1.3.0rc29, `--max_batch_size 256 --max_seq_len 32768`), the load method (users, think time, warm-up, window, seeds) and the cost. Name our runs as "our runs, Oct 2026".
- **Sources** lists public references only: papers (PagedAttention, RadixAttention/SGLang, ...), the vLLM, SGLang and TRT-LLM docs, model cards (Qwen3), public traces, plus one line "our runs, <month year>".
- **The repo trail stays in comments.** Keep `<!-- src: path -->` and `<!-- calc: ... -->` markers next to the numbers, and put run ids, Notes and Steps in an HTML comment under Sources. The hub strips comments on sync; the check script reads them.
- **Figures** are PNG made by a script committed next to the post (`docs/lessons/figures/NN_name.py` and `NN_name.png`), embedded as `![alt text](figures/NN_name.png)` with an italic caption line right below. Alt text says what the chart shows, with the main number.
- **Walk a calculation** with round numbers before giving our measured numbers.
- **Tell failures plainly.** Say what broke, what it cost, and what we do not know.

## Added rules

1. **Every paragraph has a concrete number or example.** No paragraph that only argues.
2. **Real repo numbers only.** If a figure is not in `docs/reports/results-slo-table.md`, a note or the CHANGELOG, do not use it. Never invent a detail, a run, a quote or a cause.
3. **Label the kind of number:** measured, computed from a config, or assumed. A computed number says how: "144 KiB per token = 36 layers x 8 KV heads x 128 x 2 x 2 bytes (computed)".
4. **Two numbers are compared only when the setup matches.** If think time, seeds or hardware differ, say so before the comparison.
5. **Mark the mechanism** as shown by evidence or as "our reading".
6. **Key results, Limits, Reproduce and Sources sections are required** (the script checks the headings and rejects repo-internal references anywhere in the visible text, code blocks included). The closing line is fixed.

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
