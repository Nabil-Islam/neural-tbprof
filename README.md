# neural-tbprof

**Neural network drug-resistance prediction for *Mycobacterium tuberculosis*, initialised from the WHO mutation catalogue.**

Catalogue-based tools like [TB-Profiler](https://github.com/jodyphelan/TBProfiler) predict resistance by looking up known mutations. They work well for first-line drugs, but miss a large share of resistance to newer drugs such as bedaquiline, clofazimine and delamanid. `neural-tbprof` keeps the catalogue as its starting point. Each drug is a single-layer neural network whose weights start at the catalogue's variant effects, and the network then learns from ~44,000 genomes with known drug susceptibility where the catalogue is wrong.

> MSc (Bioinformatics) research project, University of Melbourne, carried out at the Peter Doherty Institute for Infection and Immunity under Prof. Lachlan Coin and Dr. Michael Hall.


> Status: results and the `tbml` library are complete, with tests running in CI. The pipeline scripts are being refactored to remove hardcoded cluster paths; see [Running the pipeline](#running-the-pipeline).

---

## Why this approach

- **Keeps what the catalogue gets right.** Weights are initialised from WHO 2023 catalogue grades. An *anchored* L2 regulariser penalises drift away from those starting weights, rather than shrinking weights towards zero as standard L2 does. The model only departs from the catalogue where the data clearly supports it.
- **Interpretable by design.** Each drug is one dense layer over binary variant features, so every learned weight belongs to a specific mutation. Ablation of individual variants identifies the ones driving prediction changes.
- **Looks where standard pipelines don't.** The PE/PPE gene family (~10% of the genome) is usually masked. Here it is kept in, and a recurrent set of uncatalogued PE/PPE variants turns up across 12 drugs.

## Results

All tools are compared on the same held-out test isolates (a fixed 80/20 accession-level split, stratified per drug). Each network's decision threshold is chosen on a validation fold to **match TB-Profiler's specificity** for that drug, so sensitivity can be compared on equal footing. Loss weights were tuned by 5-fold cross-validation on training data only, and the test set was used once.

![Specificity on held-out test isolates](results/figures/specificity.png)

![Sensitivity on held-out test isolates](results/figures/sensitivity.png)

Open circles are the untrained networks (catalogue weights only); filled circles are after training.

**What this shows.**

- **Training improves on the catalogue it starts from**, e.g. sensitivity for ethambutol 0.81 → 0.87, levofloxacin 0.72 → 0.76, moxifloxacin 0.73 → 0.77 and clofazimine 0.03 → 0.13.
- **It does not yet beat TB-Profiler.** At matched specificity it is within 0.03 for isoniazid, rifampicin, ethambutol and streptomycin, and tied for delamanid (0.17). It is about 0.05–0.10 behind for amikacin, kanamycin, capreomycin, ethionamide and pyrazinamide.
- **The largest gaps are the fluoroquinolones** (levofloxacin −0.14, moxifloxacin −0.16), and they are already present before training, which points at the features rather than the training.
- **Newer drugs have very few resistant test isolates** (e.g. bedaquiline 5 vs 10 of 23 detected; clofazimine 4 vs 5 of 30), so differences there are within noise.
- Adding expert-rule variants (loss-of-function, as the WHO catalogue specifies) changes little, and up-weighting false positives in the loss (a 27-setting CV grid) gave no improvement.

The contribution is an interpretable, catalogue-initialised model evaluated fairly against TB-Profiler, plus a diagnosis of where the remaining gap lies.

### Limitations and next steps

- **Related isolates.** The split is by accession. *M. tuberculosis* is clonal, so closely related isolates can still fall on both sides. `scripts/make_splits.py --groups` supports cluster- or lineage-grouped splits; a grouped evaluation is the next step.
- **No significance testing yet.** McNemar tests and confidence intervals per drug are planned.
- **Phenotype quality varies by drug.** Phenotypic testing for ethambutol and pyrazinamide is less reliable, and resistance to the newer drugs is rare.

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
