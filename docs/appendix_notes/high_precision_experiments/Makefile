PYTHON ?= python3
IMAGE_FIGURES = extended-functions svd-comparison npu-comparison warm-start inverse-square-root

.PHONY: all figures preview
all: figures preview

figures:
	$(PYTHON) plot_figures.py
	@for name in $(IMAGE_FIGURES); do \
		latexmk -cd -pdf -interaction=nonstopmode -halt-on-error figures/$$name.tex || exit; \
		pdftoppm -singlefile -r 144 -png figures/$$name.pdf figures/$$name || exit; \
	done

preview:
	latexmk -pdf -interaction=nonstopmode -halt-on-error appendix-preview.tex
