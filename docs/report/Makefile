# make pdf       build build/main.pdf
# make clean
# make overleaf  self-contained zip (figures copied in) for Overleaf -> New Project -> Upload Project
# Copies of the outputs go to docs/report/ of the MAIN checkout (also when built in a worktree), git-ignored.
MAIN = $(shell cd $$(git rev-parse --git-common-dir)/.. && pwd)
LATEXMK = latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir=build

pdf:
	$(LATEXMK) main.tex
	mkdir -p $(MAIN)/docs/report && cp build/main.pdf $(MAIN)/docs/report/report-draft.pdf
	@echo "-> $(MAIN)/docs/report/report-draft.pdf"

clean:
	rm -rf build

overleaf:
	rm -rf build/overleaf build/report-overleaf.zip
	mkdir -p build/overleaf/figures
	cp -R common chapters main.tex build/overleaf/
	cp -R figures/. build/overleaf/figures/
	cd build/overleaf && zip -qr ../report-overleaf.zip .
	mkdir -p $(MAIN)/docs/report && cp build/report-overleaf.zip $(MAIN)/docs/report/report-overleaf.zip
	@echo "-> $(MAIN)/docs/report/report-overleaf.zip (set the compiler to XeLaTeX on Overleaf)"

.PHONY: pdf clean overleaf
