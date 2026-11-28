import json
from pathlib import Path

import pytest

from llm_eval_harness.config.exceptions import DatasetError
from llm_eval_harness.config.settings import settings
from llm_eval_harness.data.generate_dataset import generate_dataset
from llm_eval_harness.data.loader import load_qa_dataset


def test_load_valid_dataset():
    if not Path(settings.qa_dataset_path).exists():
        generate_dataset()
    pairs = load_qa_dataset()
    assert len(pairs) == 50
    assert len(set(p.id for p in pairs)) == 50


def test_missing_file_raises():
    with pytest.raises(DatasetError):
        load_qa_dataset("data/raw/does_not_exist.json")


def test_malformed_json_raises(tmp_path):
    bad_file = tmp_path / "bad.json"
    bad_file.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(DatasetError):
        load_qa_dataset(str(bad_file))


def test_empty_dataset_raises(tmp_path):
    empty_file = tmp_path / "empty.json"
    empty_file.write_text(json.dumps({"qa_pairs": []}), encoding="utf-8")
    with pytest.raises(DatasetError):
        load_qa_dataset(str(empty_file))
