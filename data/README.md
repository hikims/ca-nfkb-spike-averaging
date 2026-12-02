# Input data

`hek293/` holds three tables of Ca2+ spike events of HEK293 cells. They were derived from the public data set of
Azzoni et al., "Stochastic model of IP3-induced Ca2+ spiking of HEK293 cells", PLoS Comput. Biol. 21, e1013322 (2025),
Zenodo https://doi.org/10.5281/zenodo.14779474 (CC BY 4.0), by the scripts of the repository
https://github.com/hikims/KMOU-Calcium-experiment (https://doi.org/10.5281/zenodo.24272657), and are copied here unchanged
so that the programs of this repository run without it.

| file | content | written by (KMOU-Calcium-experiment) |
|---|---|---|
| `events_canonical.csv` | one row per spike: record, stimulation step, dose, train, spike time, interspike interval, amplitude, width | `data_dose_units/data_dose_units.py` |
| `segment_table.csv` | one row per segment (196 segments): number of spikes, mean interval, CV, skewness, serial correlation | `data_dose_units/data_dose_units.py` |
| `m1_data_train_stats.csv` | the same segments with the statistics used for the comparison with the Ca2+ model | `m1_isi_variability` |

Times are in seconds. If you use these tables, cite the data set of Azzoni et al.
