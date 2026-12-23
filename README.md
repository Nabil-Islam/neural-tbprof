# neural-tbprof

**Neural network drug-resistance prediction for *Mycobacterium tuberculosis*, initialised from the WHO mutation catalogue.**

Catalogue-based tools like [TB-Profiler](https://github.com/jodyphelan/TBProfiler) predict resistance by looking up known mutations. They work well for first-line drugs, but miss a large share of resistance to newer drugs such as bedaquiline, clofazimine and delamanid. `neural-tbprof` keeps the catalogue as its starting point. Each drug is a single-layer neural network whose weights start at the catalogue's variant effects, and the network then learns from ~44,000 genomes with known drug susceptibility where the catalogue is wrong.

> MSc (Bioinformatics) research project, University of Melbourne, carried out at the Peter Doherty Institute for Infection and Immunity under Prof. Lachlan Coin and Dr. Michael Hall.


> **In use:** the trained model has been integrated into Unevenly, a web app built by Prof. Lachlan Coin's group at the Doherty Institute.

> Status: results and the `tbml` library are complete, with tests running in CI. Input locations are configurable; see [Running the pipeline](#running-the-pipeline).

---

## Why this approach

- **Keeps what the catalogue gets right.** Weights are initialised from WHO 2023 catalogue grades. An *anchored* L2 regulariser penalises drift away from those starting weights, rather than shrinking weights towards zero as standard L2 does. The model only departs from the catalogue where the data clearly supports it.
- **Interpretable by design.** Each drug is one dense layer over binary variant features, so every learned weight belongs to a specific mutation. Ablation of individual variants identifies the ones driving prediction changes.
- **Looks where standard pipelines don't.** The PE/PPE gene family (~10% of the genome) is usually masked. Here it is kept in, and a recurrent set of uncatalogued PE/PPE variants turns up across 12 drugs.

## Results

All tools are compared on the same 8,950 held-out test isolates (a fixed 80/20 accession-level split, stratified per drug). Each network's decision threshold is chosen on a validation fold to **match TB-Profiler's specificity** for that drug, so sensitivity can be compared on equal footing. Loss weights were tuned by 5-fold cross-validation on training data only, and the test set was used once.

![Specificity on held-out test isolates](results/figures/specificity.png)

![Sensitivity on held-out test isolates](results/figures/sensitivity.png)

Open circles are the untrained networks (catalogue weights only); filled circles are after training.

| Drug | n | TB-Profiler sens. | WHO NN sens. (untrained → trained) | WHO+ER NN sens. | TB-Profiler spec. | WHO+ER NN spec. | TB-Profiler F1 | WHO+ER NN F1 |
|:--|--:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| AMK | 4127 | **0.836** | 0.783 → 0.777 | 0.777 | 0.989 | 0.989 | **0.860** | 0.824 |
| BDQ | 1907 | **0.435** | 0.217 → 0.217 | 0.217 | 0.978 | 0.982 | **0.267** | 0.161 |
| CAP | 2868 | **0.750** | 0.681 → 0.681 | 0.681 | 0.975 | 0.979 | **0.750** | 0.718 |
| CFZ | 2121 | **0.167** | 0.033 → 0.133 | 0.133 | 0.987 | 0.990 | **0.161** | 0.145 |
| DLM | 1654 | 0.174 | 0.174 → 0.174 | 0.174 | 0.999 | 0.999 | 0.286 | 0.286 |
| EMB | 6605 | **0.904** | 0.811 → 0.874 | 0.874 | 0.908 | 0.918 | 0.779 | 0.779 |
| ETO | 2864 | **0.812** | 0.696 → 0.721 | 0.721 | 0.885 | 0.894 | **0.721** | 0.678 |
| INH | 8088 | **0.930** | 0.904 → 0.919 | 0.919 | 0.971 | 0.977 | **0.939** | 0.938 |
| KAN | 4119 | **0.835** | 0.786 → 0.790 | 0.790 | 0.980 | 0.984 | **0.836** | 0.823 |
| LFX | 3595 | **0.899** | 0.723 → 0.756 | 0.756 | 0.972 | 0.974 | **0.885** | 0.805 |
| LZD | 2213 | **0.367** | 0.267 → 0.300 | 0.300 | 0.996 | 0.994 | **0.440** | 0.346 |
| MFX | 3392 | **0.929** | 0.732 → 0.768 | 0.768 | 0.927 | 0.929 | **0.772** | 0.688 |
| PZA | 4377 | **0.817** | 0.708 → 0.712 | 0.720 | 0.970 | 0.967 | **0.834** | 0.768 |
| RIF | 8013 | **0.958** | 0.939 → 0.939 | 0.940 | 0.978 | 0.978 | **0.953** | 0.944 |
| STP | 3109 | **0.815** | 0.770 → 0.784 | 0.784 | 0.936 | 0.942 | **0.842** | 0.827 |

**Bold** marks the higher sensitivity or F1 of TB-Profiler and the trained WHO+ER network (specificity is matched by design). `n` is test isolates with a phenotype for that drug. Full table (precision, every model): [`results/metrics/test_perf_metrics.csv`](results/metrics/test_perf_metrics.csv).

**What this shows.**

- **Training improves on the catalogue it starts from**, e.g. sensitivity for ethambutol 0.81 → 0.87, levofloxacin 0.72 → 0.76, moxifloxacin 0.73 → 0.77 and clofazimine 0.03 → 0.13. The gain is not universal: amikacin drops slightly (0.783 → 0.777), and bedaquiline, capreomycin, delamanid and rifampicin do not move.
- **It does not yet beat TB-Profiler.** At matched specificity it is within 0.03 for isoniazid, rifampicin, ethambutol and streptomycin, and tied for delamanid (0.17). It is about 0.05–0.10 behind for amikacin, kanamycin, capreomycin, ethionamide and pyrazinamide.
- **The largest gaps are the fluoroquinolones** (levofloxacin −0.14, moxifloxacin −0.16), and they are already present before training, which points at the features rather than the training.
- **Newer drugs have very few resistant test isolates** (e.g. bedaquiline 5 vs 10 of 23 detected; clofazimine 4 vs 5 of 30), so differences there are within noise.
- **Expert rules add nothing after training.** The trained WHO and WHO+ER networks give identical results on 13 of 15 drugs (they differ by at most 0.008, on pyrazinamide and rifampicin). Before training the expert rules do change some calls, but at TB-Profiler's specificity training converges to the same model.
- Up-weighting false positives in the loss (a 27-setting CV grid) gave no improvement.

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

Requires Python ≥ 3.9. Dependencies (TensorFlow, tf_keras, NumPy, pandas, SciPy, scikit-learn, matplotlib) are listed in `pyproject.toml`. `cyvcf2`, used by the VCF-reading scripts, is not a dependency of the `tbml` package: `pip install cyvcf2` as well to run those.

### What works from a clean clone

Straight after the clone, with no extra data:

```bash
pytest -q                 # the tbml unit tests
python -c "import tbml.splits, tbml.thresholds"
python scripts/plot.py    # redraws the README figures from results/metrics/
```

Everything else needs inputs that are too large to ship. `data/` holds three
example VCFs, enough to exercise the data-preparation scripts end to end but
not to reproduce any result.

**Inputs you have to supply** (see *Input locations* below for where they go):

| Input | Needed by | Where to get it |
|---|---|---|
| Per-isolate VCFs (~44,000) | `label_data.py`, `augment_snp.py`, `make_index.py` | ENA/SRA accessions in `results/essentials/vcf_list.txt`, variant-called and annotated with SnpEff `ANN` fields |
| `samples.csv` (phenotypes, one row per run, R/S per drug, `lineage` column) | `label_data.py`, `enrich_snps.py` | the study's phenotype table |
| H37Rv annotation `NC_000962.3.gff3` | `augment_snp.py`, `edit_snp.py` | NCBI |
| `data/sheet1.csv`, `data/sheet2.csv` | `catalogue_snps.py`, `augment_snp.py` | shipped with the repo (WHO 2023 catalogue sheets) |
| `results/essentials/who_snps.json` (catalogue variant → drug) | nearly every script | `python scripts/catalogue_snps.py`, from the two sheets above |
| TB-Profiler outputs: `NEW_classifications.csv`, `results/essentials/NEW_updated_runs.json`, `results/matrices/<drug>/`, `flagged_snps.csv` | `comp.py`, the `filt` variant set, `--ref-runs` | `analysis/fn_enrichment/` rebuilds these from TB-Profiler calls |

With those in place the scripts create every output directory they need, so
no `mkdir` is required first. The order is in *Steps*.

`FINAL_SNP.json` is no longer needed: the scripts that read it used only its
drug names, which are `who_snps.json`'s.

**Known gap:** `make_index.py` orders the matrix columns through a Python
`set`, so rerunning it can give a different column order. The matrix and its
lookup table are written together and stay consistent, but weights or saved
models from an earlier run will not line up with a freshly built matrix, and
nothing warns you. Rebuild `weights.py` and the forward pass whenever you
rebuild the matrix.

## Running the pipeline

### Input locations

Everything the scripts read from outside `results/` is set in [`tbml/paths.py`](tbml/paths.py). Put the files at the default locations, or point these environment variables at them:

| Variable | What it is | Default |
|---|---|---|
| `TBPROF_DIR` | TB-Profiler working directory: `resources/data/samples.csv` (phenotypes), `resources/data/NEW_classifications.csv`, `results/matrices/`, `results/essentials/NEW_updated_runs.json`, `results/flagged_snps.csv` | `data/tbprof` |
| `VCF_DIR` | VCFs, as `<VCF_DIR>/<run>/<file>` or `<VCF_DIR>/<file>`. Only file names are taken from `results/essentials/vcf_list.txt`, not its folders | `data` |
| `H37RV_GFF` | H37Rv annotation, NC_000962.3 in GFF3 | `data/NC_000962.3.gff3` |
| `TBPROF_PREDICTIONS` | TB-Profiler summary table (only `analysis/fn_enrichment/tb_classify.py`) | `$TBPROF_DIR/resources/data/tbprofiler_summary.csv` |

The SLURM scripts use the same variables. They carry the original project's `--account`; override it with `sbatch --account=<yours>`.

### Steps

Run the scripts from the repository root, in this order. `<set>` is one of `who`, `er` or `filt`.

```bash
# 1. Data preparation (run once)
python scripts/catalogue_snps.py        # WHO catalogue sheets -> who_snps.json
python scripts/label_data.py            # attach phenotypes to each isolate's VCF
python scripts/augment_snp.py           # map catalogue variants to genes and positions
python scripts/filtered_snps.py         # build the filtered variant set

# 2. Build matrices and initial weights (per variant set)
python scripts/make_index.py <set>      # variant index and lookup table
python scripts/weights.py <set>         # catalogue-initialised weight matrix

# 3. Fixed accession-level split (run once, then commit splits.csv)
python scripts/make_splits.py

# 4. Baseline and training
python scripts/forward_pass.py <set>    # untrained (catalogue-only) baseline
python scripts/comp.py                  # TB-Profiler's operating point
python scripts/train.py <set> --ref-runs $TBPROF_DIR/results/essentials/NEW_updated_runs.json

# 5. Comparison and figures
python scripts/comp.py                  # again, now with the trained models
python scripts/plot.py
```

The cross-resistance model is `scripts/train_cr.py`, started from what
`scripts/weights_cr.py` and `scripts/forward_pass_cr.py` build. Note that
`weights_cr.py` overwrites `<name>_WEIGHTS_AUG.npz` with its nine-drug non-CR
block, so rerun `weights.py` before going back to the single-layer pipeline.

On a SLURM cluster, submit from the repository root: `train_all.sh` (all three
variant sets), `train_cr.sh`, `tune_loss.sh`.

> **Full dataset:** the complete ~44,000-genome input isn't included because of its size. Genomes are public on ENA/SRA (accessions in `results/essentials/vcf_list.txt`), and the catalogue is the [WHO 2023 mutation catalogue](https://www.who.int/publications/i/item/9789240082410). `data/` contains three example VCFs for testing.

## Data sources

- **Genomes:** public *M. tuberculosis* sequencing data from ENA/SRA, variant-called and profiled with TB-Profiler.
- **Catalogue:** WHO *Catalogue of mutations in Mycobacterium tuberculosis complex and their association with drug resistance*, 2nd edition (2023).

## Citation

A manuscript is in preparation. Until then, please cite this repository:

> Islam N. *neural-tbprof: catalogue-initialised neural networks for M. tuberculosis drug-resistance prediction.* GitHub, 2026.

## Contact

Nabil Islam · nabil8976@gmail.com
