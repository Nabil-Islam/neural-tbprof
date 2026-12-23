from cyvcf2 import VCF
import pandas as pd
import json

from tbml.paths import RESULTS, TBPROF_DATA, VCF_LIST

# --- Need to construct a 15 drug long vector for each vcf ---
# --- 1 for resistant, 0 for susceptible ---
# --- Impute missing values with 1 ---

# STORE DRUG LIST
with open(RESULTS / "essentials/FINAL_SNP.json") as f:
    drug_snps = json.load(f)

drugs = list(drug_snps.keys())
lower_drugs = [d.lower() for d in drugs]

# STORE GROUND TRUTHS
ground_truth = pd.read_csv(TBPROF_DATA / "samples.csv")

# ALL VCFS TO BE CHECKED
runs = pd.read_csv(VCF_LIST, sep=" ", header=None)
runs.columns = ['run']
runs['run'] = runs['run'].apply(lambda x: x.split("/")[-1].split(".")[0])

# MERGE VCFS WITH RUNS
labelled_vcfs = pd.DataFrame(None, index=runs['run'], columns=lower_drugs)
for _, row in ground_truth.iterrows():
    for drug in lower_drugs:
        if pd.notna(row[drug]):
            if row[drug] == 'S':
                labelled_vcfs.loc[row['run'], drug] = 0
            elif row[drug] == 'R':
                labelled_vcfs.loc[row['run'], drug] = 1
(RESULTS / 'essentials').mkdir(parents=True, exist_ok=True)
labelled_vcfs.to_csv(RESULTS / 'essentials/labelled_vcfs.csv')
