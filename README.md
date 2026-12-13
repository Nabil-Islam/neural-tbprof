# neural-tbprof

**Neural network drug-resistance prediction for *Mycobacterium tuberculosis*, initialised from the WHO mutation catalogue.**

Catalogue-based tools like [TB-Profiler](https://github.com/jodyphelan/TBProfiler) predict resistance by looking up known mutations. They work well for first-line drugs, but miss a large share of resistance to newer drugs such as bedaquiline, clofazimine and delamanid. `neural-tbprof` keeps the catalogue as its starting point. Each drug is a single-layer neural network whose weights start at the catalogue's variant effects, and the network then learns from ~44,000 genomes with known drug susceptibility where the catalogue is wrong.

> MSc (Bioinformatics) research project, University of Melbourne, carried out at the Peter Doherty Institute for Infection and Immunity under Prof. Lachlan Coin and Dr. Michael Hall.

![Per-drug sensitivity: TB-Profiler vs neural-tbprof](results/figures/sensitivity.png)

*Sensitivity only. Specificity is in [`results/figures/specificity.png`](results/figures/specificity.png); see Results for the trade-off.*

> Status: results and the `tbml` library are complete, with tests running in CI. The pipeline scripts are being refactored to remove hardcoded cluster paths; see [Running the pipeline](#running-the-pipeline).

---

## Why this approach

- **Keeps what the catalogue gets right.** Weights are initialised from WHO 2023 catalogue grades. An *anchored* L2 regulariser penalises drift away from those starting weights, rather than shrinking weights towards zero as standard L2 does. The model only departs from the catalogue where the data clearly supports it.
- **Interpretable by design.** Each drug is one dense layer over binary variant features, so every learned weight belongs to a specific mutation. Ablation of individual variants identifies the ones driving prediction changes.
- **Looks where standard pipelines don't.** The PE/PPE gene family (~10% of the genome) is usually masked. Here it is kept in, and a recurrent set of uncatalogued PE/PPE variants turns up across 12 drugs.

## Results

Held-out test set (8,942 isolates; per-drug n in the metrics files). TB-Profiler (TBP) is compared with the WHO + expert-rules network (NN). Decision thresholds for the network were tuned on a validation split to favour sensitivity, so it runs at a lower specificity than TB-Profiler for most drugs. **Bold** marks the better value in each pair.

| Drug | Sens. TBP | Sens. NN | Spec. TBP | Spec. NN | F1 TBP | F1 NN |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| AMK | 0.844 | **0.881** | **0.989** | 0.801 | **0.862** | 0.457 |
| BDQ | 0.531 | **0.722** | **0.983** | 0.823 | **0.364** | 0.072 |
| CAP | 0.785 | **0.871** | **0.977** | 0.787 | **0.777** | 0.423 |
| CFZ | 0.166 | **0.296** | **0.987** | 0.979 | 0.162 | **0.203** |
| DLM | 0.181 | **0.478** | **0.999** | 0.979 | 0.294 | **0.319** |
| EMB | 0.916 | **0.950** | **0.905** | 0.816 | **0.782** | 0.695 |
| ETO | **0.807** | 0.801 | **0.888** | 0.869 | **0.721** | 0.698 |
| INH | 0.934 | **0.949** | **0.973** | 0.877 | **0.943** | 0.879 |
| KAN | 0.840 | **0.875** | **0.979** | 0.804 | **0.836** | 0.493 |
| LFX | **0.913** | 0.816 | **0.972** | 0.921 | **0.892** | 0.742 |
| LZD | 0.414 | **0.600** | **0.997** | 0.823 | **0.502** | 0.082 |
| MFX | **0.923** | 0.868 | **0.919** | 0.829 | **0.753** | 0.586 |
| PZA | 0.846 | **0.890** | **0.969** | 0.796 | **0.850** | 0.631 |
| RIF | **0.959** | 0.941 | 0.978 | **0.984** | **0.954** | 0.951 |
| STP | 0.844 | **0.926** | **0.939** | 0.803 | **0.862** | 0.808 |

**What this shows.**

- At these thresholds the network has higher sensitivity than TB-Profiler for 11 of 15 drugs, but this is mostly bought with lower specificity (often ~0.80 against TB-Profiler's ~0.97–0.99). TB-Profiler has the higher F1 for 13 of 15 drugs.
- The exceptions are **clofazimine and delamanid**, two newer drugs that the catalogue covers poorly: there the network improves sensitivity at near-identical specificity, and has the higher F1.
- When thresholds are instead set to match TB-Profiler's specificity (`results/metrics/test_perf_metrics.csv`), TB-Profiler's sensitivity is equal or higher for most drugs.

So the network is not a drop-in replacement for TB-Profiler. Its value is as an interpretable way to see where phenotype data disagrees with the catalogue, and to surface candidate uncatalogued resistance variants (see *Why this approach*).

Results for the WHO-only and WHO + expert rules + filtered variant sets, plus AUC and thresholds, are in `results/metrics/<set>/*_by_drug_metrics.csv`.

### Limitations

- **Random train/test split.** Isolates were split at random, and *M. tuberculosis* is highly clonal, so closely related isolates can appear in both training and test sets. This likely inflates test performance; a lineage- or cluster-held-out evaluation is the next step.
- **Phenotype quality varies by drug.** Phenotypic testing for pyrazinamide and some newer drugs is known to be noisy, and resistant isolates are rare for bedaquiline, clofazimine, delamanid and linezolid (wide uncertainty on those numbers).

## How it works

```
 ENA/SRA genomes (VCF)          WHO 2023 catalogue
         │                              │
         ▼                              ▼
 label isolates with phenotypes   catalogue → JSON, map variants to genes
         │                              │
         └──────────────┬───────────────┘
                        ▼
      sparse binary matrix  (~44,000 isolates × ~26,000 variants)
                        ▼
      per-drug weight matrix initialised from catalogue grades
                        ▼
      anchored fine-tuning (masked, class-weighted BCE; 15 drug outputs)
                        ▼
      threshold selection → per-drug metrics, ablation, figures
```

Three variant sets are compared, each passed to the scripts as an argument:

| Argument | Variant set |
|----------|-------------|
| `who` | WHO 2023 catalogue variants only |
| `er` | WHO catalogue plus expert-rule variants |
| `filt` | Expert rules, filtered to variants enriched in false-negative calls |

The `_CR` variants of each run are an attempt to incorporate WHO cross-resistance data. 

## Repository layout

```
tbml/                 Reusable library: models, losses, metrics, thresholds, plotting
  models.py           Anchored dense models (catalogue-initialised, L2-to-anchor)
  losses.py           Masked, class-weighted binary cross-entropy (handles missing phenotypes)
  metrics.py          Masked F1 / AUC across 15 drug outputs
  thresholds.py       Per-drug decision threshold selection
scripts/              Pipeline steps (run in the order below)
analysis/fn_enrichment/  False-negative enrichment analysis that builds the `filt` variant set
tests/                Unit tests for tbml (run with `pytest`; also run in CI)
data/                 Small example inputs (3 VCFs, WHO catalogue sheets)
results/figures/      Summary figures
results/metrics/      Per-drug metric tables
```

## Installation

```bash
git clone https://github.com/Nabil-Islam/neural-tbprof.git
cd neural-tbprof
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

Requires Python ≥ 3.9. Dependencies (TensorFlow, tf_keras, NumPy, pandas, SciPy, scikit-learn, matplotlib) are listed in `pyproject.toml`.

## Running the pipeline

Note: some scripts still contain hardcoded paths from the HPC environment where the analysis was run (/data/scratch/...). I’m replacing these with command-line arguments. Until then, edit the paths at the top of each script to point to your local results/ directory

Run the scripts from the repository root, in this order. `<set>` is one of `who`, `er` or `filt`.

```bash
# 1. Data preparation (run once)
python scripts/label_data.py            # attach phenotypes to each isolate's VCF
python scripts/augment_snp.py           # map catalogue variants to genes and positions
python scripts/filtered_snps.py         # build the filtered variant set

# 2. Build matrices and initial weights (per variant set)
python scripts/make_index.py <set>      # variant index and lookup table
python scripts/weights.py <set>         # catalogue-initialised weight matrix

# 3. Baseline and training
python scripts/forward_pass.py <set>    # untrained (catalogue-only) baseline
python scripts/train.py <set>           # anchored fine-tuning

# 4. Comparison and figures
python scripts/comp.py                  # compare against TB-Profiler
python scripts/plot.py
```

On a SLURM cluster, `shell.sh` runs training for all three variant sets.

> **Full dataset:** the complete ~44,000-genome input isn't included because of its size. Genomes are public on ENA/SRA (accessions in `results/essentials/vcf_list.txt`), and the catalogue is the [WHO 2023 mutation catalogue](https://www.who.int/publications/i/item/9789240082410). `data/` contains three example VCFs for testing.

## Data sources

- **Genomes:** public *M. tuberculosis* sequencing data from ENA/SRA, variant-called and profiled with TB-Profiler.
- **Catalogue:** WHO *Catalogue of mutations in Mycobacterium tuberculosis complex and their association with drug resistance*, 2nd edition (2023).

## Citation

A manuscript is in preparation. Until then, please cite this repository:

> Islam N. *neural-tbprof: catalogue-initialised neural networks for M. tuberculosis drug-resistance prediction.* GitHub, 2026.

## Contact

Nabil Islam · nabil8976@gmail.com
