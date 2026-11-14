PYTHON ?= python3
IMAGE_FIGURES = extended-functions svd-comparison npu-comparison warm-start inverse-square-root
PAPER_FIGURES = svd-comparison extended-functions npu-comparison inverse-square-root optimizer-width warm-start boosting-original boosting-hard-functions
PAPER_PDFS = $(addprefix figures/,$(addsuffix .pdf,$(PAPER_FIGURES)))

.PHONY: all figures preview package
all: figures preview

figures:
	$(PYTHON) plot_figures.py
	@for name in $(IMAGE_FIGURES); do \
		latexmk -cd -pdf -interaction=nonstopmode -halt-on-error figures/$$name.tex || exit; \
		pdftoppm -singlefile -r 144 -png figures/$$name.pdf figures/$$name || exit; \
	done

preview:
	latexmk -pdf -interaction=nonstopmode -halt-on-error appendix-preview.tex

package: appendix.tex preamble.tex $(PAPER_PDFS)
	mkdir -p quill-experiments/figures
	cp appendix.tex preamble.tex quill-experiments/
	cp $(PAPER_PDFS) quill-experiments/figures/
	zip -q -FS quill-experiments.zip quill-experiments/appendix.tex quill-experiments/preamble.tex $(addprefix quill-experiments/,$(PAPER_PDFS))
