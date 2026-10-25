# Writing style for the report

This checklist is for every chapter, and it extends the writing rules in `README.md`. It draws on Peyton Jones (*How to write a great research paper*), Knuth et al. (*Mathematical Writing*), Mermin (*What's wrong with these equations?*), Zobel (*Writing for Computer Science*), Williams (*Style*), Strunk and White (rule 13), the Google developer documentation style guide, university guides on tense in theses, and lists of signs of machine-written text (Wikipedia *Signs of AI writing*, Pangram).

## 1. Content: what a reader can trust

- **Every claim carries its number and its source.** Do: "0.956 at 225 users, 0.521 at 600 (one run each, session 8a)". Do not: "attainment drops sharply".
- **Say what kind of number it is: measured, modelled or assumed.** Do: "a decode token costs 1.975 ms *in the bf16 roofline model*". Do not give a modelled share (43.7 % of GPU time) as the answer to a research question without its model.
- **Define a term once, before its first use, and keep it.** For example, "users" means the closed-loop users $U$ of Section 1.2 everywhere. Do not call them "concurrent users" in one place and "registered users" in another. The same goes for "load generator" (the tool we run) and "simulator" (the queue model of Chapter 4): one name per thing.
- **Define a concept in one place and point to it later.** Prefill, decode, TTFT, TPOT, the SLO tiers and $U = C(R+Z)/R$ belong in Chapter 1 or 2. Later chapters cite the section or equation, for example "(Eq. 1)". Do not re-derive them.
- **State a limit once, where it applies, and collect all the limits in Chapter 10.** Do not tell the 225-against-260 story three times in one chapter.
- **Explain the mechanism with evidence, or mark it as our reading.** Do: "the dip at 150 users is a burst: replaying the real arrivals reproduces it (note 12)". Do not: "the difference comes from the way DuckDB reads only the needed columns" when nobody profiled it.
- **Check that the reasoning is consistent.** If misses come from long prompts, do not also blame bursts. If a threshold is defined per class (rag and code get twice the TTFT), use the per-class limit in every argument.

## 2. Sentences

- **Vary the sentence length.** Mix short statements with longer explanations. Avoid strings of clauses joined by colons and semicolons.
- **Make the actors the subjects and their actions the verbs** (Williams). Do: "the prefill of one 7,686-token prompt blocks every short request behind it". Do not: "head-of-line blocking occurrence is observed".
- **Use "we" for our choices and actions.** Use past tense for what we did and measured. Use present tense for what a table or figure shows and for general facts. Do: "We measured three seeds; Table 6 shows the edge."
- **Cut empty words** (Strunk and White). Remove "honest", "on purpose", "by design", "it is worth noting", "the central difficulty", "clearly". Do not write "The hatched ranges are honest" or "The limits of this experiment are honest and small". Name the limit instead.
- **Ration the contrast template "X, not Y".** Chapter 3 uses it 14 times. Keep one per section at most, where the contrast is the point.
- **Do not open a sentence with a symbol or a number** (Knuth). Do: "The value $U$ is ...". Do not: "$U$ is ...".

## 3. Structure and layout

- **Do not fix one template for every block.** A table does not always need a bold **Reading.** paragraph and a bold **Worked example.** Write one only when the table needs explaining, and fold it into the running text. Chapter 3 has 11 "Reading." paragraphs and Chapter 1 has 7. This repetition is the strongest sign that the text was machine-written.
- **Do not overuse bold run-in headers.** Use `\paragraph{}` only where a reader would scan for it.
- **Use lists only for parallel items** (steps, research questions). Do not split an argument into bullets.
- **Introduce each figure and table in the text before it appears**, then say what to look at: "Figure 7 shows code requests rising from 11 % to 51 % of the traffic between 08:00 and 20:00". Every table and figure needs a `\ref` in the text. The caption must match what is drawn. If the caption explains an artefact (a flat step or a spike), check that the artefact is real.
- **Keep floats near their text.** Do not let two full float pages split a sentence, and do not leave half-empty float pages. Use `[tbp]`, smaller widths, or move a figure.
- **Use footnotes for sources, not for arguments.** If a footnote needs three sentences, the point belongs in the text or the point is not needed.

## 4. Numbers, units, notation

- **Thousands:** write 1,000, 49,063,752 and 7,686, never `1\,000`. Use "k" only in figure tick labels, never in prose ("3,000 tokens", not "3k" or "3.5 k").
- **Put a non-breaking space between a number and its unit:** `353~MB`, `0.5~s`, `21.6~ms`, `24~GB`. Use one unit per quantity in a chapter, for example per-token costs in ms (0.066 ms) rather than 0.000066 s.
- **Write percentages as `61.8\,\%`.** Keep the same number of decimals within a table column, so p90 is "1,142", not "1,142.3".
- **Write layouts as `1~$\times$~L4` everywhere,** in the text, the tables and the figures.
- **Give mean ± sd with n:** "$0.906 \pm 0.017$ (3 seeds)". When attainment is pooled over seeds, say so and give the reason it differs from the mean of the seeds (0.896 against 0.906).
- **Number every displayed equation and cite it by number** (Mermin). Punctuate an equation as part of its sentence.
- **Cite repository notes one way:** "note 13, section 4", or `docs/notes/13` as the README says. Do not mix that with full file paths.
