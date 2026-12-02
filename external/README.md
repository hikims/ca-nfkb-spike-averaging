# External code

`m1_noiseform_sde.c` is the simulation kernel of the Ca2+ model (bounded noise in the recovery of the IP3 receptor),
copied unchanged from the repository https://github.com/hikims/KMOU-Calcium-experiment (folder `revision_csf`,
https://doi.org/10.5281/zenodo.24272657; same author, MIT license). `scripts/make_ca_traces.sh` compiles it and writes
the Ca2+ traces used by `c01_averaging`. The other programs simulate the same model through `src/rd_ca.hpp`.
