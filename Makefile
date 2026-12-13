# EPAGOGE Collatz Carry-Horizon & Cross-Radix Torus Program (Volumes I & II, v20.0.0)
# Author: Justin T. Hill <justin@epagoge.io> (EPAGOGE Research)

PDFLATEX ?= $(shell command -v pdflatex 2>/dev/null || echo /Library/TeX/texbin/pdflatex)
CARGO ?= $(shell command -v cargo 2>/dev/null || echo $(HOME)/.cargo/bin/cargo)
RUSTC ?= $(shell command -v rustc 2>/dev/null || echo $(HOME)/.cargo/bin/rustc)
PYTHON ?= python3

VOL1 := EPAGOGE_Collatz_Carry_Horizon_Shtuka_Monograph_Dec2026
VOL2 := EPAGOGE_Cross_Radix_Torus_and_Squaring_Tower_Theorems_Dec2026
OVERVIEW := EPAGOGE_Collatz_Program_Executive_Overview_Vol1_and_Vol2_Dec2026
SQUARING := EPAGOGE_Binary_Squaring_Tower_Sparsity_and_3M_Exclusion_Dec2026
NOTE := EPAGOGE_Collatz_2Adic_Budget_Trap_and_Adelic_Escape_Note_Dec2026

.PHONY: all paper verify-check verify-vol2-check verify-fast verify-full clean

all: paper verify-check verify-vol2-check

paper:
	cd paper && $(PDFLATEX) -interaction=nonstopmode -halt-on-error $(VOL1).tex >/dev/null
	cd paper && $(PDFLATEX) -interaction=nonstopmode -halt-on-error $(VOL1).tex >/dev/null
	cd paper && $(PDFLATEX) -interaction=nonstopmode -halt-on-error $(VOL1).tex >/dev/null
	cd paper && $(PDFLATEX) -interaction=nonstopmode -halt-on-error $(VOL2).tex >/dev/null
	cd paper && $(PDFLATEX) -interaction=nonstopmode -halt-on-error $(VOL2).tex >/dev/null
	cd paper && $(PDFLATEX) -interaction=nonstopmode -halt-on-error $(OVERVIEW).tex >/dev/null
	cd paper && $(PDFLATEX) -interaction=nonstopmode -halt-on-error $(OVERVIEW).tex >/dev/null
	cd paper && $(PDFLATEX) -interaction=nonstopmode -halt-on-error $(SQUARING).tex >/dev/null
	cd paper && $(PDFLATEX) -interaction=nonstopmode -halt-on-error $(SQUARING).tex >/dev/null
	cd paper && $(PDFLATEX) -interaction=nonstopmode -halt-on-error $(NOTE).tex >/dev/null
	cd paper && $(PDFLATEX) -interaction=nonstopmode -halt-on-error $(NOTE).tex >/dev/null
	@rm -f paper/*.aux paper/*.log paper/*.out paper/*.toc paper/*.fls paper/*.fdb_latexmk paper/*.synctex.gz
	@echo "Built all 5 PDFs in paper/"

verify-check:
	$(CARGO) check --manifest-path rust-verifier/Cargo.toml --tests

verify-vol2-check:
	$(PYTHON) -m py_compile vol2-verifiers/*.py
	@mkdir -p /tmp/vol2_rmeta_check
	@for rs in vol2-verifiers/*.rs; do \
		$(RUSTC) --emit=metadata -O "$$rs" --out-dir /tmp/vol2_rmeta_check || exit 1; \
	done
	@rm -rf /tmp/vol2_rmeta_check
	@echo "Verified syntax & compilation of all Volume II Python and Rust suites"

verify-fast:
	$(CARGO) test --manifest-path rust-verifier/Cargo.toml --release -- \
		--nocapture --skip theorem6_self_contained --skip theorem7_item2

verify-full:
	$(CARGO) test --manifest-path rust-verifier/Cargo.toml --release -- \
		--nocapture --test-threads=1

clean:
	rm -f paper/*.aux paper/*.log paper/*.out paper/*.toc paper/*.fls paper/*.fdb_latexmk paper/*.synctex.gz
	$(CARGO) clean --manifest-path rust-verifier/Cargo.toml
