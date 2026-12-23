"""
Every location the scripts read from outside results/, in one place.

Inputs that are too large to ship with the repo are found through
environment variables; each has a default inside the (git-ignored) data/
folder, so a clean clone needs no edits, only the files.

    TBPROF_DIR          TB-Profiler working directory, holding
                        resources/data/ (samples.csv, NEW_classifications.csv)
                        and results/ (matrices/, essentials/, flagged_snps.csv)
                        default: data/tbprof
    TBPROF_PREDICTIONS  TB-Profiler summary table read by tb_classify.py
                        default: $TBPROF_DIR/resources/data/tbprofiler_summary.csv
    VCF_DIR             VCFs, as <VCF_DIR>/<run>/<file> or <VCF_DIR>/<file>
                        default: data/
    H37RV_GFF           H37Rv annotation (NC_000962.3, GFF3)
                        default: data/NC_000962.3.gff3

Relative paths in these variables are relative to the current directory.

No tensorflow dependency.
"""

import os
from pathlib import Path


def _repo_root():
    """The clone this file sits in (pip install -e), else the current directory."""
    root = Path(__file__).resolve().parents[1]
    return root if (root / 'pyproject.toml').exists() else Path.cwd()


def _env_path(name, default):
    value = os.environ.get(name)
    return Path(value).expanduser() if value else Path(default)


REPO = _repo_root()
DATA = REPO / 'data'
RESULTS = REPO / 'results'
VCF_LIST = RESULTS / 'essentials/vcf_list.txt'

TBPROF_DIR = _env_path('TBPROF_DIR', DATA / 'tbprof')
TBPROF_DATA = TBPROF_DIR / 'resources/data'
TBPROF_RESULTS = TBPROF_DIR / 'results'
TBPROF_PREDICTIONS = _env_path('TBPROF_PREDICTIONS',
                               TBPROF_DATA / 'tbprofiler_summary.csv')
VCF_DIR = _env_path('VCF_DIR', DATA)
GFF = _env_path('H37RV_GFF', DATA / 'NC_000962.3.gff3')


def find_vcf(filename):
    """
    Locate '<run>.masked.vcf.gz' under VCF_DIR, in its own <run>/ folder or
    directly inside VCF_DIR.
    """
    run = filename.split('.')[0]
    for path in (VCF_DIR / run / filename, VCF_DIR / filename):
        if path.exists():
            return str(path)
    raise FileNotFoundError(
        f"{filename} not found in {VCF_DIR} or {VCF_DIR / run}; "
        "set VCF_DIR to the folder holding the VCFs")


def read_vcf_list(path=VCF_LIST):
    """
    VCF paths in vcf_list.txt order (the row order of every matrix). Only the
    file names in the list are used: its folders are those of the machine the
    list was written on.
    """
    with open(path) as f:
        return [find_vcf(line.strip().split('/')[-1]) for line in f if line.strip()]
