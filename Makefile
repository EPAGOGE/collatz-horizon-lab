# EPAGOGE Collatz Carry-Horizon, Shtuka Gauge & Bond-Dimension-S MPS Suite
# Author: Justin T. Hill <justin@epagoge.io> (EPAGOGE Research)

PDFLATEX ?= pdflatex
CARGO ?= cargo

MONOGRAPH := EPAGOGE_Collatz_Carry_Horizon_Shtuka_Monograph_Dec2026
NOTE := EPAGOGE_Collatz_2Adic_Budget_Trap_and_Adelic_Escape_Note_Dec2026

.PHONY: all paper verify-check verify-fast verify-full clean

all: paper verify-check

paper:
	cd paper && $(PDFLATEX) -interaction=nonstopmode -halt-on-error $(MONOGRAPH).tex >/dev/null
	cd paper && $(PDFLATEX) -interaction=nonstopmode -halt-on-error $(MONOGRAPH).tex >/dev/null
	cd paper && $(PDFLATEX) -interaction=nonstopmode -halt-on-error $(MONOGRAPH).tex >/dev/null
	cd paper && $(PDFLATEX) -interaction=nonstopmode -halt-on-error $(NOTE).tex >/dev/null
	cd paper && $(PDFLATEX) -interaction=nonstopmode -halt-on-error $(NOTE).tex >/dev/null
	@rm -f paper/*.aux paper/*.log paper/*.out paper/*.toc paper/*.fls paper/*.fdb_latexmk paper/*.synctex.gz
	@echo "Built paper/$(MONOGRAPH).pdf and paper/$(NOTE).pdf"

verify-check:
	$(CARGO) check --manifest-path rust-verifier/Cargo.toml --tests

verify-fast:
	$(CARGO) test --manifest-path rust-verifier/Cargo.toml --release -- \
		--nocapture --skip theorem6_self_contained --skip theorem7_item2

verify-full:
	$(CARGO) test --manifest-path rust-verifier/Cargo.toml --release -- \
		--nocapture --test-threads=1

clean:
	rm -f paper/*.aux paper/*.log paper/*.out paper/*.toc paper/*.fls paper/*.fdb_latexmk paper/*.synctex.gz
	$(CARGO) clean --manifest-path rust-verifier/Cargo.toml
