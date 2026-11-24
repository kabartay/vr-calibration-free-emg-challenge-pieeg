import pytest

from aura.adapters.submission_csv import CsvSubmission


def test_writes_sample_header(tmp_path):
    path = tmp_path / "s.csv"
    CsvSubmission(path).write(["a0000", "a0001"], ["rest", "thumb-up"])
    assert path.read_text().splitlines() == ["action_id,gesture", "a0000,rest", "a0001,thumb-up"]


@pytest.mark.parametrize("ids,gestures", [(["a", "a"], ["rest", "rest"]), (["a"], ["wave"]), (["a"], [])])
def test_rejects_invalid(tmp_path, ids, gestures):
    with pytest.raises(ValueError):
        CsvSubmission(tmp_path / "s.csv").write(ids, gestures)
