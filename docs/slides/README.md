# Slides

| File | What |
|---|---|
| `intro-0811.pdf` | The three introduction slides due 08/11 (topic, data sources, problems), 1920x1080, 3 pages. |
| `intro-0811/slides.html` | Source of the PDF (plain HTML, Poppins from Google Fonts, figures in `img/`). |

Rebuild the PDF (needs Google Chrome):

```
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --disable-gpu --no-pdf-header-footer \
  --virtual-time-budget=8000 --print-to-pdf=docs/slides/intro-0811.pdf file://$PWD/docs/slides/intro-0811/slides.html
```

The same slides are in the Slides artifact "Mini-project Introduction (08-11)" (Momos design look without the logo, name or mascots); the speaker notes are only in the artifact.
Figures come from `results/traces/` (`fig_lengths_cdf.png`, `fig_arrivals.png`); the arrivals figure is small on the slide and should be redrawn larger for the final deck.
