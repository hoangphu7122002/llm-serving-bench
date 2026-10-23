# make pdf       build build/main.pdf
# make clean
# make overleaf  self-contained zip (figures copied in) for Overleaf -> New Project -> Upload Project
LATEXMK = latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir=build

pdf:
	$(LATEXMK) main.tex

clean:
	rm -rf build

overleaf:
	rm -rf build/overleaf build/report-overleaf.zip
	mkdir -p build/overleaf/figures
	cp -R common chapters main.tex build/overleaf/
	cp -R figures/. build/overleaf/figures/
	cd build/overleaf && zip -qr ../report-overleaf.zip .
	@echo "-> build/report-overleaf.zip (set the compiler to XeLaTeX on Overleaf)"

.PHONY: pdf clean overleaf
