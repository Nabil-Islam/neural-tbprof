"""
Tests for tbml.splits, the fixed accession-level train/test/CV split.

Inputs are small hand-written arrays: y is (n_isolates, n_drugs) with
1.0 resistant, 0.0 susceptible, NaN untested.
"""

import numpy as np
import pandas as pd
import pytest

from tbml.splits import (iterative_stratify, load_split, make_splits,
                         split_summary)


def runs_of(n):
    return np.array([f"R{i:03d}" for i in range(n)])


def y_with_rare_label(n=100, n_resistant=10):
    """One drug, `n_resistant` resistant isolates, the rest susceptible."""
    y = np.zeros((n, 1))
    y[:n_resistant, 0] = 1.0
    return y


def write_splits(path, rows):
    pd.DataFrame(rows, columns=['run', 'split', 'fold', 'group']).to_csv(
        path, index=False)
    return path


def simple_splits_file(tmp_path, n_train=8, n_folds=2, n_test=2):
    """train rows R000.. in round-robin folds, then test rows, fold -1."""
    rows = [(f"R{i:03d}", 'train', i % n_folds, f"R{i:03d}") for i in range(n_train)]
    rows += [(f"R{i:03d}", 'test', -1, f"R{i:03d}")
             for i in range(n_train, n_train + n_test)]
    return write_splits(tmp_path / 'splits.csv', rows)


# ---------------------------------------------------------------------------
# iterative_stratify / make_splits
# ---------------------------------------------------------------------------

def test_every_isolate_is_assigned_exactly_once():
    runs = runs_of(40)
    splits = make_splits(runs, y_with_rare_label(40, 6), test_frac=0.2, n_folds=4)

    assert len(splits) == 40
    assert set(splits['run']) == set(runs)
    assert not splits['run'].duplicated().any()


def test_test_rows_have_fold_minus_one_and_train_rows_a_real_fold():
    splits = make_splits(runs_of(40), y_with_rare_label(40, 6),
                         test_frac=0.2, n_folds=4)

    is_test = splits['split'] == 'test'
    assert (splits.loc[is_test, 'fold'] == -1).all()
    assert splits.loc[~is_test, 'fold'].between(0, 3).all()
    # every fold is actually used, or a CV run would train on nothing
    assert set(splits.loc[~is_test, 'fold']) == {0, 1, 2, 3}


def test_untested_isolates_are_still_assigned():
    """A row that is NaN for every drug carries no label to stratify on."""
    runs = runs_of(20)
    y = np.full((20, 2), np.nan)
    y[:4, 0] = 1.0
    y[4:8, 0] = 0.0                       # 12 isolates are untested everywhere

    splits = make_splits(runs, y, test_frac=0.2, n_folds=2)

    assert set(splits['run']) == set(runs)
    assert splits['split'].isin(['train', 'test']).all()


def test_rare_resistant_isolates_are_spread_across_the_split():
    """
    10 resistant isolates, test_frac 0.2: an exact 2.0 is impossible, so the
    assertion is a range, not equality. A split that ignored labels could
    easily put 0 or 5 resistant isolates in test.
    """
    n, n_res = 100, 10
    splits = make_splits(runs_of(n), y_with_rare_label(n, n_res),
                         test_frac=0.2, n_folds=5)

    resistant = set(runs_of(n)[:n_res])
    in_test = splits[splits['split'] == 'test']['run']
    assert len(set(in_test) & resistant) in (2, 3)


def test_rare_resistant_isolates_are_spread_across_the_folds():
    n, n_res, n_folds = 100, 20, 5
    splits = make_splits(runs_of(n), y_with_rare_label(n, n_res),
                         test_frac=0.2, n_folds=n_folds)

    resistant = set(runs_of(n)[:n_res])
    train = splits[splits['split'] == 'train']
    per_fold = [len(set(train[train['fold'] == k]['run']) & resistant)
                for k in range(n_folds)]
    # 16 resistant isolates over 5 folds: 3 or 4 each, never a fold with none
    assert min(per_fold) >= 2, per_fold
    assert max(per_fold) - min(per_fold) <= 2, per_fold


@pytest.mark.parametrize('seed', [42, 7])
def test_susceptible_isolates_are_balanced_too(seed):
    """
    Stratifying on resistant isolates alone would leave each drug's tested
    denominator lopsided. Drug 1 here is tested in 30 isolates, all
    susceptible, and untested in the other 70: with no resistant isolate to
    place, only the susceptible counts keep those 30 in proportion.

    30 x 0.2 is a whole number, and the susceptible counts pin it, so this
    asserts exactly 6 rather than a range.
    """
    n = 100
    y = np.full((n, 2), np.nan)
    y[:, 0] = 0.0
    y[:10, 0] = 1.0
    y[:30, 1] = 0.0                       # tested, all susceptible

    splits = make_splits(runs_of(n), y, test_frac=0.2, n_folds=5, seed=seed)

    tested_drug1 = set(runs_of(n)[:30])
    in_test = set(splits[splits['split'] == 'test']['run'])
    assert len(in_test & tested_drug1) == 6


def test_groups_never_straddle_train_and_test():
    runs = runs_of(40)
    groups = np.array(['c1'] * 6 + ['c2'] * 6 + [f"s{i}" for i in range(28)])
    y = y_with_rare_label(40, 8)

    splits = make_splits(runs, y, test_frac=0.2, n_folds=4, groups=groups)

    by_side = splits.groupby('split')['group'].apply(set)
    assert not (by_side.get('train', set()) & by_side.get('test', set()))


def test_groups_never_straddle_two_cv_folds():
    runs = runs_of(40)
    groups = np.array(['c1'] * 6 + ['c2'] * 6 + [f"s{i}" for i in range(28)])

    splits = make_splits(runs, y_with_rare_label(40, 8), test_frac=0.2,
                         n_folds=4, groups=groups)

    train = splits[splits['split'] == 'train']
    folds_per_group = train.groupby('group')['fold'].nunique()
    assert (folds_per_group == 1).all(), folds_per_group[folds_per_group > 1]


def test_group_column_falls_back_to_the_run_id():
    """Without groups, each isolate is its own group."""
    splits = make_splits(runs_of(20), y_with_rare_label(20, 4), n_folds=2)
    assert (splits['group'] == splits['run']).all()


def test_same_seed_reproduces_the_split():
    args = (runs_of(60), y_with_rare_label(60, 9))
    a = make_splits(*args, test_frac=0.2, n_folds=3, seed=42)
    b = make_splits(*args, test_frac=0.2, n_folds=3, seed=42)
    pd.testing.assert_frame_equal(a, b)


def test_a_different_seed_can_give_a_different_split():
    args = (runs_of(60), y_with_rare_label(60, 9))
    a = make_splits(*args, test_frac=0.2, n_folds=3, seed=42)
    c = make_splits(*args, test_frac=0.2, n_folds=3, seed=7)
    assert not a['split'].equals(c['split']) or not a['fold'].equals(c['fold'])


def test_iterative_stratify_honours_the_proportions():
    y = y_with_rare_label(100, 20)
    assignment = iterative_stratify(y, [0.5, 0.3, 0.2], seed=1)

    counts = np.bincount(assignment, minlength=3)
    assert counts.sum() == 100
    assert abs(counts[0] - 50) <= 5 and abs(counts[2] - 20) <= 5, counts


def test_split_summary_counts_resistant_over_tested():
    runs = runs_of(20)
    y = np.full((20, 1), np.nan)
    y[:10, 0] = 1.0
    y[10:16, 0] = 0.0                     # 10 R, 6 S, 4 untested

    splits = make_splits(runs, y, test_frac=0.2, n_folds=2)
    summary = split_summary(splits, y, ['drug'])

    totals = [tuple(int(x) for x in cell.split('/'))
              for cell in summary['drug']]
    assert sum(r for r, _ in totals) == 10
    assert sum(t for _, t in totals) == 16
    assert summary['n'].sum() == 20


# ---------------------------------------------------------------------------
# load_split
# ---------------------------------------------------------------------------

def test_masks_follow_the_order_of_runs_not_the_file(tmp_path):
    path = simple_splits_file(tmp_path)
    shuffled = ['R009', 'R000', 'R008', 'R003']      # two test, two train

    masks = load_split(path, shuffled)

    assert list(masks['test']) == [True, False, True, False]
    assert list(masks['train_pool']) == [False, True, False, True]
    assert list(masks['fold']) == [-1, 0, -1, 3 % 2]


def test_test_and_train_pool_partition_the_rows(tmp_path):
    path = simple_splits_file(tmp_path)
    masks = load_split(path, [f"R{i:03d}" for i in range(10)])

    assert (masks['test'] | masks['train_pool']).all()
    assert not (masks['test'] & masks['train_pool']).any()


def test_train_and_val_partition_the_training_pool(tmp_path):
    path = simple_splits_file(tmp_path)
    masks = load_split(path, [f"R{i:03d}" for i in range(10)], val_fold=1)

    assert not (masks['train'] & masks['val']).any()
    assert ((masks['train'] | masks['val']) == masks['train_pool']).all()
    assert masks['val'].any() and masks['train'].any()
    assert not (masks['val'] & masks['test']).any()


def test_no_train_or_val_keys_without_val_fold(tmp_path):
    masks = load_split(simple_splits_file(tmp_path), ['R000', 'R008'])
    assert set(masks) == {'test', 'train_pool', 'fold'}


def test_missing_accession_raises(tmp_path):
    path = simple_splits_file(tmp_path)
    with pytest.raises(ValueError, match='not in'):
        load_split(path, ['R000', 'NOT_IN_FILE'])


def test_duplicate_accession_in_runs_raises(tmp_path):
    path = simple_splits_file(tmp_path)
    with pytest.raises(ValueError, match='duplicate'):
        load_split(path, ['R000', 'R001', 'R000'])


def test_duplicate_accession_in_the_split_file_raises(tmp_path):
    """
    A run listed twice in splits.csv used to make .loc return extra rows, so
    the masks came back longer than `runs` and every later row of the matrix
    was indexed by the wrong mask element, with no error.
    """
    path = write_splits(tmp_path / 'splits.csv', [
        ('R000', 'train', 0, 'R000'),
        ('R000', 'test', -1, 'R000'),
        ('R001', 'train', 1, 'R001'),
    ])
    with pytest.raises(ValueError, match='duplicate'):
        load_split(path, ['R000', 'R001'])


@pytest.mark.parametrize('val_fold', [-1, 2, 99])
def test_val_fold_out_of_range_raises(tmp_path, val_fold):
    path = simple_splits_file(tmp_path, n_folds=2)
    with pytest.raises(ValueError, match='val_fold'):
        load_split(path, [f"R{i:03d}" for i in range(10)], val_fold=val_fold)


@pytest.mark.parametrize('val_fold', [0, 1])
def test_val_fold_at_the_edges_of_the_range_works(tmp_path, val_fold):
    path = simple_splits_file(tmp_path, n_folds=2)
    masks = load_split(path, [f"R{i:03d}" for i in range(10)], val_fold=val_fold)
    assert masks['val'].sum() == 4


def test_integer_like_run_ids_survive_the_csv_round_trip(tmp_path):
    """Accessions are read as str; '007' must not come back as 7."""
    path = write_splits(tmp_path / 'splits.csv', [
        ('007', 'train', 0, '007'), ('008', 'test', -1, '008')])

    masks = load_split(path, ['007', '008'])

    assert list(masks['test']) == [False, True]
