# Markdown slides (Marp). Run from the repo root as `make slides`, or here as `make`.
#   make slides        build every deck: build/<deck>.pdf + .html + .pptx
#   make slides-todo   list every [TBD ...] left in the decks, exit 1 if any (gate for the final submission)
#   make slides-clean  delete build/
# One deck only:  make -C docs/slides DECKS=intro-0811
# Guide: docs/slides/README.md

# Tested version. Bump it on purpose, rebuild, and look at the PDFs.
MARP_VERSION := 4.5.1
MARP         := npx --yes @marp-team/marp-cli@$(MARP_VERSION)
export CHROME_PATH ?= /Applications/Google Chrome.app/Contents/MacOS/Google Chrome

DECKS    ?= $(filter-out README %.notes-vi,$(basename $(notdir $(wildcard *.md))))
THEME    := theme/momos.css
MARPOPTS := --theme $(THEME) --html --allow-local-files
BUILD    := build

.DEFAULT_GOAL := all
.PHONY: all slides todo slides-todo clean slides-clean slides-vi

all slides: $(foreach d,$(DECKS),$(BUILD)/$(d).pdf $(BUILD)/$(d).html $(BUILD)/$(d).pptx)

# Every output depends on its deck, the theme and the figures it shows.
FIGS := $(wildcard figures/* ../../results/traces/*.png ../report/figures/*.png)

$(BUILD)/%.pdf: %.md $(THEME) $(FIGS)
	@mkdir -p $(BUILD)
	$(MARP) $< $(MARPOPTS) --pdf -o $@

# Marp writes file paths as typed (relative to docs/slides/); fix_html_paths.py adds one ../ for build/.
$(BUILD)/%.html: %.md $(THEME) $(FIGS)
	@mkdir -p $(BUILD)
	$(MARP) $< $(MARPOPTS) -o $@
	python3 fix_html_paths.py $@

# The .pptx holds one picture per slide (Marp's normal mode): the look is exact, the text is not
# editable in PowerPoint. Speaker notes are kept. For editable text change slides, not the .pptx.
$(BUILD)/%.pptx: %.md $(THEME) $(FIGS)
	@mkdir -p $(BUILD)
	$(MARP) $< $(MARPOPTS) --pptx -o $@

# Decks whose speaker notes are the Vietnamese video script (presenter view: open the .html, press P;
# or the .pptx in PowerPoint's presenter view). Generated, gitignored.
VI_DECKS := mini-project seminar
slides-vi:
	@mkdir -p $(BUILD)
	@for d in $(VI_DECKS); do python3 notes_vi.py $$d.md ../submission/video-script-$$d-vi.md $$d.notes-vi.md || exit 1; \
	  env -u CHROME_PATH $(MARP) $$d.notes-vi.md $(MARPOPTS) -o $(BUILD)/$$d.notes-vi.html && python3 fix_html_paths.py $(BUILD)/$$d.notes-vi.html; \
	  env -u CHROME_PATH $(MARP) $$d.notes-vi.md $(MARPOPTS) --pptx -o $(BUILD)/$$d.notes-vi.pptx; done

todo slides-todo:
	@python3 todo.py $(addsuffix .md,$(DECKS))

clean slides-clean:
	rm -rf $(BUILD)
