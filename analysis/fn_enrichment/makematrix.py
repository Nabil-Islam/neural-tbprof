import pandas as pd
import json
import numpy as np
from cyvcf2 import VCF
from tqdm import tqdm
from pathlib import Path
import scipy.sparse as sp

from tbml.paths import TBPROF_DATA, TBPROF_RESULTS, find_vcf

df = pd.read_csv(
    TBPROF_DATA / 'NEW_classifications.csv')

with open(TBPROF_RESULTS / 'essentials/NEW_updated_runs.json') as f:
    run_dict = json.load(f)

snp_path = TBPROF_RESULTS / 'essentials/NEW_snps.txt'
with open(snp_path) as f:
    snp_list = f.read().splitlines()

snp_lu = {snp: i for i, snp in enumerate(snp_list)}

drugs = df['drug'].unique()

for drug in drugs:
    # Create drug dir
    dir_path = TBPROF_RESULTS / 'matrices' / drug
    dir_path.mkdir(parents=True, exist_ok=True)

    for classif in ['FN', 'FP', 'TN', 'TP']:

        if run_dict[classif].get(drug):
            runs = run_dict[classif][drug]
        else:
            continue

        rows = []
        cols = []

        for i, run in tqdm(enumerate(runs), desc='going through samples', total=len(runs)):
            vcf = VCF(find_vcf(f'{run}.masked.vcf.gz'))

            for variant in vcf:
                pos = variant.start + 1
                ref = variant.REF
                for alt in variant.ALT:
                    snp = f'{pos}_{ref}_{alt}'
                    if snp in snp_lu.keys():
                        rows.append(i)
                        cols.append(snp_lu[snp])

        rows = np.array(rows, dtype=np.int32)
        cols = np.array(cols, dtype=np.int32)
        data = np.ones(len(rows), dtype=np.int8)

        matrix = sp.coo_matrix(
            (data, (rows, cols)),
            shape=(len(runs), len(snp_lu.keys()))
        )

        file_path = Path(dir_path/f'{classif}_{drug}_snps.npz')
        sp.save_npz(file_path, matrix)
