import importlib

import pytest

from tbml import paths

VARS = ['TBPROF_DIR', 'TBPROF_PREDICTIONS', 'VCF_DIR', 'H37RV_GFF']


@pytest.fixture
def load(monkeypatch):
    """Reload tbml.paths with only the given variables set."""
    def _load(**env):
        for v in VARS:
            monkeypatch.delenv(v, raising=False)
        for k, v in env.items():
            monkeypatch.setenv(k, str(v))
        return importlib.reload(paths)
    yield _load
    monkeypatch.undo()
    importlib.reload(paths)


def test_defaults_are_inside_the_repo(load):
    p = load()
    for path in (p.TBPROF_DIR, p.TBPROF_PREDICTIONS, p.VCF_DIR, p.GFF, p.RESULTS):
        assert p.REPO in path.parents


def test_environment_overrides(load, tmp_path):
    p = load(TBPROF_DIR=tmp_path, H37RV_GFF=tmp_path / 'x.gff3')
    assert p.TBPROF_RESULTS == tmp_path / 'results'
    assert p.TBPROF_DATA == tmp_path / 'resources/data'
    assert p.GFF == tmp_path / 'x.gff3'


def test_vcf_list_ignores_listed_folders_and_keeps_order(load, tmp_path):
    (tmp_path / 'B').mkdir()
    (tmp_path / 'B/B.masked.vcf.gz').touch()      # one folder per run
    (tmp_path / 'A.masked.vcf.gz').touch()        # flat
    listing = tmp_path / 'list.txt'
    listing.write_text('/elsewhere/B/B.masked.vcf.gz\n/elsewhere/A/A.masked.vcf.gz\n')
    p = load(VCF_DIR=tmp_path)
    assert p.read_vcf_list(listing) == [str(tmp_path / 'B/B.masked.vcf.gz'),
                                        str(tmp_path / 'A.masked.vcf.gz')]


def test_missing_vcf_names_the_variable_to_set(load, tmp_path):
    p = load(VCF_DIR=tmp_path)
    with pytest.raises(FileNotFoundError, match='VCF_DIR'):
        p.find_vcf('ERR1.masked.vcf.gz')
