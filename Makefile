# One-command entry points. Everything here runs without an FPGA card; the hardware steps are listed by
# `make help` and documented in README.md.
#
# Two Python environments are used (exact versions in setup/env_fpga.yml and setup/env_cpu.yml):
#   PY_FPGA  Python 3.8, Qiskit 1.2.4, NumPy 1.24 : host compiler, golden model, runtime, tests
#   PY_CPU   Python 3.11, NumPy 2.4, pandas 3.0, matplotlib 3.11 : analysis, tables, figures
# `make setup` creates both under envs/ with micromamba. To use interpreters you already have, pass them:
#   make setup test reproduce PY_FPGA=/path/to/python3.8 PY_CPU=/path/to/python3.11

SHELL      := /bin/bash
ENVS       ?= envs
PY_FPGA    ?= $(ENVS)/fpga/bin/python
PY_CPU     ?= $(ENVS)/cpu/bin/python
MICROMAMBA ?= micromamba
BUILD      ?= build
XILINX_HLS ?= /tools/Xilinx/Vitis_HLS/2023.2
CXX        ?= g++
XCLBIN     ?= builds/sv128_e8w/sv.xclbin

export PYTHONDONTWRITEBYTECODE := 1
export PYTHONNOUSERSITE        := 1
export MPLCONFIGDIR            ?= $(CURDIR)/$(BUILD)/mplconfig

.PHONY: help setup lint test test-quick reproduce tables figures check paper paper-submitted csim bitstreams hw-test clean

help:
	@echo "Hardware free:"
	@echo "  make setup       create envs/fpga and envs/cpu (micromamba), or check PY_FPGA / PY_CPU if given"
	@echo "  make lint        syntax checks of all Python and shell sources (ruff as well, if installed)"
	@echo "  make test        compiler and golden model vs Qiskit, wide gates, mocked four card runtime, exchange arithmetic"
	@echo "  make test-quick  the same without the wide gate sweep (about 20 minutes shorter)"
	@echo "  make reproduce   regenerate every table, macro and figure from results/raw and compare with the committed ones"
	@echo "  make paper       build the manuscript PDF (needs latexmk)"
	@echo "  make paper-submitted  build the revision as submitted and the original submission"
	@echo "Needs Vitis 2023.2 / Alveo U55C cards:"
	@echo "  make csim        C simulation of the complex128 engine against the golden model (g++ with the Vitis HLS headers)"
	@echo "  make bitstreams  download the release bitstreams and check their SHA-256"
	@echo "  make hw-test     functional check on the cards (XCLBIN=...)"

setup:
	PY_FPGA="$(PY_FPGA)" PY_CPU="$(PY_CPU)" MICROMAMBA="$(MICROMAMBA)" ENVS="$(ENVS)" setup/setup.sh

lint:
	scripts/lint.sh "$(PY_CPU)"

test-quick:
	$(PY_FPGA) sv128/tests/test_compiler_model.py
	$(PY_FPGA) sv128/tests/test_runtime_mock.py
	$(PY_FPGA) baseline/test_exchange_math.py

test: test-quick
	$(PY_FPGA) sv128/tests/test_wide_gates.py

reproduce: tables figures check

tables:
	$(PY_CPU) scripts/make_tables.py

figures:
	mkdir -p $(MPLCONFIGDIR)
	$(PY_CPU) scripts/make_figures.py

check:
	$(PY_CPU) scripts/check_reproduction.py

paper: tables figures
	cd paper/revised && latexmk -pdf -interaction=nonstopmode -halt-on-error main_revised.tex

# the revision as submitted (paper/manuscript/) and the original submission (built from paper/revised/, whose class
# file and figures it uses); not regenerated from the data
paper-submitted:
	mkdir -p build/paper-submitted build/paper-original
	cd paper/manuscript && latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=../../build/paper-submitted manuscript.tex
	cd paper/revised && latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=../../build/paper-original ../original-submission/submitted_main.tex
	@echo "revision as submitted: build/paper-submitted/manuscript.pdf; original submission: build/paper-original/submitted_main.pdf"

$(BUILD)/sv128_tb: sv128/kernels/sv128_engine.cpp sv128/kernels/tb.cpp
	@test -f $(XILINX_HLS)/include/ap_int.h || { echo "set XILINX_HLS to a Vitis HLS install (needs include/ap_int.h)"; exit 2; }
	mkdir -p $(BUILD)
	$(CXX) -O2 -std=c++14 -I$(XILINX_HLS)/include $^ -o $@

csim: $(BUILD)/sv128_tb
	$(PY_FPGA) sv128/tests/test_csim.py $(CURDIR)/$(BUILD)/sv128_tb

bitstreams:
	scripts/fetch_bitstreams.sh

hw-test:
	$(PY_FPGA) sv128/tests/test_hw.py $(XCLBIN) 8 4 12,16,20

clean:
	rm -rf $(BUILD)
