# Averaging of stochastic Ca2+ spike trains by a slow bounded signaling cascade: code and numerical results

C++ programs, Python figure scripts and stored numerical results for the manuscript

> M. Kim, "Averaging of stochastic Ca2+ spike trains by a slow bounded signaling cascade: Mean input, integrated
> variability, and spatial filtering" (2026).

The paper studies a bounded feed-forward cascade (a reduced tree of an NF-kB pathway model) driven by a train of Ca2+
spikes. It proves an averaging theorem (Theorem 1), gives the first-order correction of the stationary means in closed
form (Theorem 2) and extends both to a reaction-diffusion version of the cascade (Theorem 3). The programs here produce
every simulation, figure, table and number quoted in the paper and its supplementary material. The proofs are in the
supplementary material of the paper, not in this repository.

## Contents

```
src/        C++17 programs (one file per calculation) and headers:
            cascade.hpp (cascade), inputs.hpp (pulse trains, Ca2+ traces), theory.hpp (closed forms),
            rd_ca.hpp (Ca2+ model in one space dimension), rd_cascade.hpp, rd_theory.hpp (reaction-diffusion cascade),
            gennet.hpp (cascade variants with other time scales and feedback), stats.hpp, cli.hpp
scripts/    Python: plot_*.py (figures), number_table.py (numbers quoted in the text), make_supp_tables.py (tables),
            sym_theorem3.py (symbolic check of a first-order coefficient), two shell scripts for batches of runs
results/    stored output of the programs (CSV, with .meta files that record the settings of a run)
data/       HEK293 spike tables used by c06, c09 and c13 (see data/README.md for source and license)
external/   simulation kernel of the Ca2+ model, used to write the Ca2+ traces for c01 (see external/README.md)
Makefile    builds the programs; targets for the runs and the figures
```

## Requirements

- a C++17 compiler and `make` (the stored results were produced with Apple clang 17 on macOS; the programs use
  `std::thread`, flag `-pthread`);
- Python 3 with numpy, pandas and matplotlib (used versions: 2.3, 2.2, 3.10) for the figures and tables;
- optional: `latex`, `dvipng` and `gs`. When all three are found, the figure text is set with LaTeX; otherwise
  matplotlib's own text rendering is used.

## Build and run

```bash
make                              # builds all programs into this folder
./c16_timescales                  # every program runs from this folder and writes into results/
./c07_noise_fingerprint tau=60    # arguments are key=value; the defaults are listed in the header of each source file
make paper-figures                # figures of the paper from the stored results -> figure/ (PNG, PDF, EPS)
python3 scripts/number_table.py   # numbers quoted in the text -> results/number_table.csv
python3 scripts/make_supp_tables.py   # Table III and Tables S1, S2 as LaTeX -> tables/
```

`make paper-figures` and the two Python commands need only the stored results. Running a program again overwrites its
stored output.

## Programs and where their output is used

Run times are for the default arguments on a 32-thread workstation.

| program | calculation | used in the paper | run time |
|---|---|---|---|
| `c01_averaging` | cascade driven by traces of the Ca2+ model and by pulse protocols, against the averaged cascade | text of Sec. II B (averaging theorem) | minutes |
| `c02_node0` | exact mean of the input node for renewal square pulses against the first-order formula; Monte Carlo check | text of Sec. II C; Sec. S3 | 1 s |
| `c03_downstream` | stationary means of all nodes under renewal pulses against the first-order prediction | Fig. 2, Figs. S2, S3 | 10 min |
| `c04_sign_rule` | single-stage decoder with a Hill readout: sign of the effect of irregular timing | exploratory; not used in the paper | 10 s |
| `c05_pathwise` | expected path error against the time scale of the cascade | Fig. S1 | 1 s |
| `c06_hek293` | surrogate calculation on the HEK293 segments (renewal square pulses) | text of Sec. II H; Sec. S6 | 1 s |
| `c07_noise_fingerprint` | Ca2+ model: mean input and integrated variability measured on simulated traces; sweep of the receptor noise; change of the stimulus against inhibition of IKK | Fig. 8, Fig. S17 | 10 s |
| `c08_covariance` | covariance of the driven cascade against the solution of the Lyapunov equation | text of Sec. II C | 1 min |
| `c09_hek_renewal` | HEK293 spike trains: pooled, bias-corrected serial correlation of the intervals | Figs. S12, S13 | 1 s |
| `c10_matched_load` | pulse waveform, baseline and interval law at equal mean input and integrated variability | Fig. 4, Fig. S4 | 5 min |
| `c11_robustness` | cascade variants: other time scales, negative feedback, fast input kinase | Fig. 11, Table S2 | 10 min |
| `c12_nonrenewal` | pulse trains with serially correlated intervals (hidden two-state Markov chain) | Fig. 5, Figs. S5, S6, Table S1 | 3 min |
| `c13_hek_drift` | HEK293 spike trains: what carries the serial correlation (trend degree, segment length, synthetic families) | Figs. 9, 10, Figs. S14-S16 | 90 s |
| `c14_correction_map` | first-order prediction over the plane of mean interval and CV; `scripts/run_c14_sims.sh` runs the 28 simulations | Fig. 3 | 1 s + 4 min |
| `c15_ca_autocov` | autocovariance of the input of the Ca2+ model for four noise amplitudes | Fig. S18 | 10 s |
| `c16_timescales` | relaxation time constants of the averaged cascade | text of Sec. II A | 1 s |
| `r00_rd_ca_record` | Ca2+ field of the spatial model with K release sites (record and interval statistics) | input of r01, r03; Fig. S10 | 3 min per record |
| `r01_rd_counting` | reaction-diffusion cascade on a recorded field: error of the averaged solution, temporal variance | Table III, Fig. S11 | 1 min |
| `r02_rd_first_order` | controlled test of the first-order correction in space (independent site inputs) | Fig. 6, Figs. S8, S9 | 30 min |
| `r03_rd_kymograph` | one run of the spatial model with the diffusion of the cascade switched on at t = 0 | Fig. 7 | not timed |

`scripts/plot_00_schematic.py` draws Fig. 1 and Fig. S7 (no data). The scripts `plot_01`, `plot_02`, `plot_04` and
`plot_06` draw diagnostic figures that are not in the paper.

## What is stored and what is not

`results/` holds the output of every program above as CSV files. Three kinds of files are left out because they are
large and can be written again:

| not stored | size | how to write it |
|---|---|---|
| Ca2+ traces for `c01_averaging` (`results/ca_traces/`) | 113 MB | `make traces` (compiles `external/m1_noiseform_sde.c`) |
| Ca2+ field records for `r01` and `r03` (`results/rd/*.bin`) | 5 x 116 MB | `make rd-records` |
| figures (`figure/`) and LaTeX tables (`tables/`) | | `make paper-figures`, `python3 scripts/make_supp_tables.py` |

`results/c13_scan1_*` is an exploratory scan of synthetic families made with an earlier version of `c13_hek_drift`. It
was used to choose the 22 settings of the final run and enters no number of the paper; its `.meta` file names the input
table by its present location.

All random seeds are fixed in the programs (argument `seed=`). On the machine used, `c06`, `c07`, `c09`, `c13`, `c15`
and `c16` were run again from this folder and reproduced the stored CSV files byte for byte; with another compiler or
another number of threads the last digits of a simulation can differ.

## Names used in the source comments

The comments were written while the paper was being drafted and use working names. Where a comment and the paper
disagree, the table above is the reference. In particular: "counting theorem" is the averaging theorem (Theorem 1);
"Lemma 1" is the exact mean of the input node (Lemma S3.1); "CSF model" is the Ca2+ model with bounded noise in the
recovery of the IP3 receptor (repository KMOU-Calcium-experiment, https://doi.org/10.5281/zenodo.24272657); "AIMS"
refers to the reaction-diffusion Ca2+ model of M. Kim, AIMS Math. 11, 27633 (2026), whose diffusion operators are
used; "MBS" refers to the pathway model from which the cascade is reduced (M. Kim, Math. Biosci., 2026); files named
`proof_*.tex` and `notes.tex` are the drafts of Secs. S1-S5 of the supplementary material.

## Data

The HEK293 spike tables in `data/hek293/` were derived from the public data set of Azzoni et al., PLoS Comput. Biol.
21, e1013322 (2025), https://doi.org/10.5281/zenodo.14779474 (CC BY 4.0). See `data/README.md`.

## License and citation

The code is released under the MIT license (`LICENSE`); the data keep the license of their source. If you use the code
or the results, please cite the paper and this repository (`CITATION.cff`).
