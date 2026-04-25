import json
from pathlib import Path

from pydantic import ValidationError

from llm_eval_harness.config.exceptions import DatasetError
from llm_eval_harness.config.logging_config import logger
from llm_eval_harness.config.settings import settings
from llm_eval_harness.data.schema import QADataset, QAPair


def load_qa_dataset(path: str | None = None) -> list[QAPair]:
    dataset_path = Path(path or settings.qa_dataset_path)

    if not dataset_path.exists():
        raise DatasetError(f"QA dataset not found at: {dataset_path}")

    try:
        raw = json.loads(dataset_path.read_text(encoding="utf-8"))
        dataset = QADataset(**raw)
    except (json.JSONDecodeError, ValidationError) as e:
        raise DatasetError(f"Invalid QA dataset format: {e}") from e

    if len(dataset.qa_pairs) == 0:
        raise DatasetError("QA dataset is empty")

    ids = [qa.id for qa in dataset.qa_pairs]
    if len(ids) != len(set(ids)):
        raise DatasetError("Duplicate QA pair IDs found in dataset")

    logger.info(f"Loaded {len(dataset.qa_pairs)} QA pairs from {dataset_path}")
    return dataset.qa_pairs


if __name__ == "__main__":
    pairs = load_qa_dataset()
    print(f"Sample: {pairs[0].model_dump_json(indent=2)}")