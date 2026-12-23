# False-negative variant enrichment

Analysis that builds the `filt` variant set. For each drug it compares variant
frequencies between TB-Profiler false negatives (phenotypically resistant,
called susceptible) and true negatives with a Fisher exact test, then flags
enriched variants and draws per-drug volcano plots.

Moved here from the former `fn-enrichement` repository. The enrichment test itself (Fisher / sub-lineage-stratified CMH, training isolates only) is now `scripts/enrich_snps.py`.

| Script | Step |
|---|---|
| `prep.py` | Collect run accessions and variants for the comparison |
| `tb_classify.py` | Classify isolates as TP / FP / TN / FN against TB-Profiler calls |
| `makematrix.py` | Build sparse variant matrices for the FN and TN groups |
| `flag_snps.py` | Annotate and flag enriched variants against the WHO catalogue |
| `volcano_plot.py` | Volcano plots of odds ratio against p-value |
| `run_slurm.sh` | Example SLURM submission script (Spartan) |

Input and output locations come from `tbml/paths.py`; see "Input locations" in the
main README. Outputs go to `$TBPROF_DIR`.
