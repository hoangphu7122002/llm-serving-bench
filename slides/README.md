# Slides as text (Marp)

Each deck is one Markdown file. You edit text, run one command, get PDF + HTML + PPTX.

| File | What |
|---|---|
| `intro-0811.md` | The 4 introduction slides (due 08/11). Written. |
| `mini-project.md` | Mini-project slides, 38 slides with speaker notes. Written; only the student ID and the closing links are `[TBD]`. Figures: `figures/make_mini_figures.py`. |
| `seminar.md` | Seminar slides (KV cache): written, 34 slides with speaker notes; figures drawn by `figures/make_seminar_figures.py`; one `[TBD]` left (author and date on the cover). |
| `theme/momos.css` | The look (Poppins, white and warm-white slides, red accent, cream / sage / blue / red-tint cards). No logo, no company name, no mascot. |
| `theme/dots-background.png` | Dotted ground, used only by the `cover` and `statement` slides. |
| `build/` | Output, git-ignored. |

## Build

```
make slides         # all decks -> slides/build/<deck>.pdf, .html, .pptx
make slides-todo    # list every [TBD ...] left; exit code 1 while any remains
make slides-clean   # delete slides/build/
make -C slides DECKS=intro-0811   # one deck only
```

Needs Node 22 (the Makefile runs `npx @marp-team/marp-cli@4.5.1`, downloaded once) and Google Chrome
(path in `CHROME_PATH`, default `/Applications/Google Chrome.app/...`). The font Poppins comes from Google Fonts,
so the first build needs internet.

- **PDF**: exact look, 1920x1080. Use this to submit.
- **HTML**: open in a browser; press `p` for the presenter view with your speaker notes.
- **PPTX**: one picture per slide, so the text is **not** editable in PowerPoint (speaker notes are kept).
  To change text, edit the Markdown and rebuild.
- If a build hangs for more than a minute (rare, Chrome start-up), press Ctrl-C and run it again.

## The rules of a slide

- Slides are separated by a line with `---`.
- `###### Section` = small red label above the title. `# Title` = title. `## Subtitle`. `### Card heading`.
- `> text` = the red takeaway band at the bottom. At most one per slide.
- Body text is at least 24 px. Red is for labels, numbers and the band, never for sentences. No emoji, no icons.
- Do not add a logo, a company name or a mascot.

## Add a slide

Copy a block, paste it between two `---` lines, change the text:

```markdown
---

###### Single GPU

# FP8 and FP8 KV

Plain paragraph, then a list:

- First point
- Second point

> One takeaway sentence
```

## Delete a slide

Delete everything from its `---` line to the line before the next `---`.

## Reorder slides

Cut a whole block (from `---` to the line before the next `---`) and paste it somewhere else. Page numbers update on their own.

## Layouts (copy and paste)

Blank lines inside the `<div>` blocks matter: Markdown is read between them.

Slide with a warm background, cover, big statement:

```markdown
<!-- _class: warm -->        warm-white background for this slide
<!-- _class: cover -->       title slide with the dotted ground (add <!-- _paginate: false -->)
<!-- _class: statement -->   one huge sentence on the dotted ground (closing, section break)
```

Two columns (`c-2-1`, `c-1-2`, `c-3-2`, `c-2-3` change the widths):

```markdown
<div class="cols">
<div class="col">

Left text

</div>
<div class="col">

Right text

</div>
</div>
```

Cards (colours: `cream`, `sage`, `blue`, `red`; no class = white; `.cards` puts them in a row):

```markdown
<div class="cards">
<div class="card cream">

### Volume

49.1 M requests

</div>
<div class="card sage">

### Variety

...

</div>
</div>
```

Stat (a big figure always comes with its reading):

```markdown
<div class="stat">
<p class="label">First answer</p>
<p class="fig">~225 users</p>
<p class="reading">on one L4 at the standard tier</p>
</div>
```

Table (a plain Markdown table):

```markdown
| Tier | Users |
|---|---|
| Strict | [TBD: number] |
```

Pills (a row of short labels; `hl` makes one gold):

```markdown
<div class="pills">
<span>Trace analysis</span>
<span class="hl">Real GPU measurements</span>
</div>
```

Flow (boxes with red arrows): see slide 1 of `intro-0811.md`. Tiles (short tinted boxes): see slide 4.

## Add a figure

Put the image anywhere in the repo (usually `results/traces/` or `report/figures/`, or a new file in `slides/figures/`)
and point to it with a path **relative to the `.md` file**:

```markdown
<figure>
<img src="../results/traces/fig_arrivals.png" alt="what the picture shows" width="900" height="400">
<figcaption>Requests per minute: bursts</figcaption>
</figure>
```

Two figures side by side: put both `<figure>` blocks inside `<div class="figs"> ... </div>`.
Do not use symlinks. Always write the `alt` text.

## Add a speaker note

An HTML comment that is not a directive is a speaker note for that slide:

```markdown
<!--
What I say on this slide, in plain sentences.
-->
```

Notes show in the HTML presenter view and in the PPTX notes pane.

## The placeholder rule

Anything not written yet is `[TBD: what goes here and where the number comes from]`.
Never write a guess where a number belongs. `make slides-todo` prints deck, slide number and text of every
`[TBD` and exits with 1; run it before submitting. When it prints "No [TBD] left." the decks are complete.

## Changing the look

Edit `theme/momos.css`, then rebuild. Keep Poppins 400 and 600 only, body at least 24 px, no dark or full-red slides, no footer.
