import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from catalogue_snps import catalogue  # noqa: E402


def write_sheets(tmp_path, rows, locs):
    """sheet1 carries two banner rows above its header, as the WHO file does."""
    s1 = tmp_path / 'sheet1.csv'
    body = pd.DataFrame(rows).to_csv(index=False)
    s1.write_text('banner one\nbanner two\n' + body)
    s2 = tmp_path / 'sheet2.csv'
    pd.DataFrame(locs).to_csv(s2, index=False)
    return s1, s2


ROWS = [
    {'variant': 'rpoB_p.Ser450Leu', 'drug': 'Rifampicin',
     'FINAL CONFIDENCE GRADING': '1) Assoc w R'},
    {'variant': 'pncA_p.His57Asp', 'drug': 'Pyrazinamide',
     'FINAL CONFIDENCE GRADING': '2) Assoc w R - Interim'},
    {'variant': 'gyrA_p.Ala90Val', 'drug': 'Levofloxacin',
     'FINAL CONFIDENCE GRADING': '3) Uncertain significance'},
    {'variant': 'no_coords', 'drug': 'Isoniazid',
     'FINAL CONFIDENCE GRADING': '1) Assoc w R'},
]
LOCS = [
    {'variant': 'rpoB_p.Ser450Leu', 'position': 761155,
     'reference_nucleotide': 'C', 'alternative_nucleotide': 'T'},
    {'variant': 'pncA_p.His57Asp', 'position': 2289212,
     'reference_nucleotide': 'G', 'alternative_nucleotide': 'C'},
    {'variant': 'gyrA_p.Ala90Val', 'position': 7570,
     'reference_nucleotide': 'C', 'alternative_nucleotide': 'T'},
]


def test_keeps_grades_1_and_2_only(tmp_path):
    got = catalogue(*write_sheets(tmp_path, ROWS, LOCS))
    assert set(got['snp']) == {'761155_C_T', '2289212_G_C'}
    assert set(got['grade']) == {'1', '2'}


def test_variant_without_coordinates_is_dropped(tmp_path):
    got = catalogue(*write_sheets(tmp_path, ROWS, LOCS))
    assert 'no_coords' not in set(got['variant'])


def test_one_mutation_with_two_coordinate_rows_gives_two_variants(tmp_path):
    locs = LOCS + [{'variant': 'rpoB_p.Ser450Leu', 'position': 761154,
                    'reference_nucleotide': 'TC', 'alternative_nucleotide': 'TT'}]
    got = catalogue(*write_sheets(tmp_path, ROWS, locs))
    rif = set(got.loc[got['drug'] == 'Rifampicin', 'snp'])
    assert rif == {'761155_C_T', '761154_TC_TT'}


def test_missing_column_is_reported(tmp_path):
    rows = [{k: v for k, v in r.items() if k != 'variant'} for r in ROWS]
    s1, s2 = write_sheets(tmp_path, rows, LOCS)
    with pytest.raises(SystemExit, match='variant'):
        catalogue(s1, s2)
