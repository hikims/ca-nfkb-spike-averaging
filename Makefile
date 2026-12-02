# Ca2+ spike counting by bounded NF-kB cascades -- src/ C++ (calculations), scripts/ Python (figures), results/, figure/
CXX ?= c++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -pedantic -pthread
PYTHON ?= python3
# the manuscript includes EPS figures (Overleaf, AIP); `make paper-figures FIGFLAGS=` writes PNG and PDF only
FIGFLAGS ?= --eps
HDR = src/cascade.hpp src/inputs.hpp src/theory.hpp src/cli.hpp
BIN = c01_averaging c02_node0 c03_downstream c04_sign_rule c05_pathwise c06_hek293 c07_noise_fingerprint c08_covariance r00_rd_ca_record r01_rd_counting r02_rd_first_order c09_hek_renewal c10_matched_load c11_robustness c12_nonrenewal c13_hek_drift c14_correction_map c15_ca_autocov c16_timescales r03_rd_kymograph

.PHONY: all clean traces rd-records r01 c01 c02 c03 c04 c05 c06 c07 c12 c13 c14 c15 c16 r03 figures paper-figures

all: $(BIN)

%: src/%.cpp $(HDR)
	$(CXX) $(CXXFLAGS) -Isrc $< -o $@
# programs that simulate the Ca2+ model also depend on its header
c07_noise_fingerprint c15_ca_autocov: src/rd_ca.hpp

clean:
	rm -f $(BIN)

# ---- inputs ------------------------------------------------------------------------------------------------
# Ca2+ model traces (author's CSF kernel) -> results/ca_traces/
traces:
	bash scripts/make_ca_traces.sh

# ---- calculations -> results/ ------------------------------------------------------------------------------
c01: c01_averaging traces
	./c01_averaging
c02: c02_node0
	./c02_node0
c03: c03_downstream
	./c03_downstream
c04: c04_sign_rule
	./c04_sign_rule
c05: c05_pathwise
	./c05_pathwise
c06: c06_hek293
	./c06_hek293
c07: c07_noise_fingerprint
	./c07_noise_fingerprint
# non-renewal (hidden Markov) pulse trains against the (ubar, Du) prediction, with its figure (all hardware threads)
c12: c12_nonrenewal
	./c12_nonrenewal
	$(PYTHON) scripts/plot_12_nonrenewal.py
# HEK293: is the pooled serial correlation carried by slow changes or by dependence between neighbouring intervals?
# (about 45 s on 32 threads), the matching slowly modulated train for the cascade, and the figure
c13: c13_hek_drift c12_nonrenewal
	./c13_hek_drift
	./c12_nonrenewal tau=60,300,1200,4800,19200 case=0.141:0.140:0.95,0.141:0.140:0 out=results/c12_hek_slow
	$(PYTHON) scripts/plot_13_hek_drift.py
# map of the first-order timing effect over (mean interval, CV) with 28 simulations (7 runs of c03, about 4 min on 32
# threads), and the slowly modulated train at the tau values of the heat map of the non-renewal test
# autocovariance of the input of the well-mixed Ca2+ model (decay of its envelope, running integral)
c15: c15_ca_autocov
	./c15_ca_autocov
# relaxation times of the averaged cascade (diagonal of the Jacobian)
c16: c16_timescales
	./c16_timescales
c14: c14_correction_map c03_downstream c12_nonrenewal
	./c14_correction_map
	bash scripts/run_c14_sims.sh
	./c12_nonrenewal tau=120,600,2400 case=0.141:0.140:0.95 seed=2 out=results/c12_hek_slow_fill
	$(PYTHON) scripts/plot_14_correction_map.py
	$(PYTHON) scripts/plot_12_nonrenewal.py
# spatial CSF model records for the reaction-diffusion decoder (sigH = 0.05; about 3 min each, run in parallel)
rd-records: r00_rd_ca_record
	./r00_rd_ca_record sigH=0 K=1 dC=0.02 tag=csf_det & ./r00_rd_ca_record sigH=0.05 K=1 dC=0.02 tag=csf_K1 & \
	./r00_rd_ca_record sigH=0.05 K=20 dC=0.02 tag=csf_K20wave & ./r00_rd_ca_record sigH=0.05 K=20 dC=1e-4 tag=csf_K20mid & \
	./r00_rd_ca_record sigH=0.05 K=20 dC=0 tag=csf_K20indep & wait
r01: r01_rd_counting
	for t in det K1 K20wave K20mid K20indep; do ./r01_rd_counting tag=csf_$$t; done

# space-time record of p50/p65 when diffusion of the downstream species is switched on (illustration; needs rd-records)
r03: r03_rd_kymograph
	./r03_rd_kymograph
	$(PYTHON) scripts/plot_r01_rd.py

# ---- figures -> figure/ -------------------------------------------------------------------------------------
figures:
	$(PYTHON) scripts/plot_00_schematic.py
	$(PYTHON) scripts/plot_01_averaging.py
	$(PYTHON) scripts/plot_02_node0.py
	$(PYTHON) scripts/plot_04_sign_rule.py
	$(PYTHON) scripts/plot_06_hek293.py
	$(MAKE) paper-figures

# figures of the manuscript (main_*) and of the supplement (supp_*): one axes per figure, drawn at print size
paper-figures:
	$(PYTHON) scripts/plot_00_schematic.py $(FIGFLAGS)
	$(PYTHON) scripts/plot_03_downstream.py $(FIGFLAGS)
	$(PYTHON) scripts/plot_05_pathwise.py $(FIGFLAGS)
	$(PYTHON) scripts/plot_07_noise_fingerprint.py $(FIGFLAGS)
	$(PYTHON) scripts/plot_09_hek_renewal.py $(FIGFLAGS)
	$(PYTHON) scripts/plot_10_matched_load.py $(FIGFLAGS)
	$(PYTHON) scripts/plot_11_robustness.py $(FIGFLAGS)
	$(PYTHON) scripts/plot_12_nonrenewal.py $(FIGFLAGS)
	$(PYTHON) scripts/plot_13_hek_drift.py $(FIGFLAGS)
	$(PYTHON) scripts/plot_14_correction_map.py $(FIGFLAGS)
	$(PYTHON) scripts/plot_15_node_map.py $(FIGFLAGS)
	$(PYTHON) scripts/plot_16_ca_autocov.py $(FIGFLAGS)
	$(PYTHON) scripts/plot_r01_rd.py $(FIGFLAGS)
	$(PYTHON) scripts/plot_r02_rd_first_order.py $(FIGFLAGS)
	$(PYTHON) scripts/make_supp_tables.py
