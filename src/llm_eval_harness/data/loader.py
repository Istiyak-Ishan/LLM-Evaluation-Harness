import json
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from llm_eval_harness.config.exceptions import DatasetError
from llm_eval_harness.config.logging_config import logger
from llm_eval_harness.config.settings import settings
from llm_eval_harness.data.schema import V2_REQUIRED_FIELDS, QADataset, QAPair


class DatasetValidationReport(BaseModel):
    """Validation summary and slice distribution counts for a QA dataset."""

    path: str
    format: str
    total_items: int
    duplicate_ids: list[str] = Field(default_factory=list)
    by_category: dict[str, int] = Field(default_factory=dict)
    by_language: dict[str, int] = Field(default_factory=dict)
    by_difficulty: dict[str, int] = Field(default_factory=dict)
    by_answerable: dict[str, int] = Field(default_factory=dict)


def _check_v2_fields(raw_item: dict, line_info: str) -> None:
    missing = [field for field in V2_REQUIRED_FIELDS if field not in raw_item]
    if missing:
        raise DatasetError(
            f"Missing required v2 field(s) {missing} at {line_info}"
        )


def _read_raw_records(
    dataset_path: Path, *, strict_v2: bool
) -> tuple[list[QAPair], str]:
    raw_text = dataset_path.read_text(encoding="utf-8")

    if dataset_path.suffix.lower() == ".jsonl":
        pairs: list[QAPair] = []
        for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise DatasetError(
                    f"Invalid JSONL at {dataset_path}:{line_no}: {exc}"
                ) from exc
            if not isinstance(obj, dict):
                raise DatasetError(
                    f"Expected JSON object at {dataset_path}:{line_no}"
                )
            if strict_v2:
                _check_v2_fields(obj, f"{dataset_path}:{line_no}")
            try:
                pairs.append(QAPair(**obj))
            except ValidationError as exc:
                raise DatasetError(
                    f"Schema validation error at {dataset_path}:{line_no}: {exc}"
                ) from exc
        return pairs, "jsonl"

    try:
        raw = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise DatasetError(f"Invalid QA dataset JSON: {exc}") from exc

    if isinstance(raw, list):
        items = raw
        if strict_v2:
            for idx, item in enumerate(items, start=1):
                if isinstance(item, dict):
                    _check_v2_fields(item, f"{dataset_path} item #{idx}")
        try:
            return [QAPair(**item) for item in items], "json_list"
        except ValidationError as exc:
            raise DatasetError(f"Invalid QA dataset format: {exc}") from exc

    if isinstance(raw, dict):
        if strict_v2 and isinstance(raw.get("qa_pairs"), list):
            for idx, item in enumerate(raw["qa_pairs"], start=1):
                if isinstance(item, dict):
                    _check_v2_fields(item, f"{dataset_path} item #{idx}")
        try:
            dataset = QADataset(**raw)
        except ValidationError as exc:
            raise DatasetError(f"Invalid QA dataset format: {exc}") from exc
        return dataset.qa_pairs, "json"

    raise DatasetError(f"Unsupported QA dataset root type in {dataset_path}")


def validate_qa_dataset(
    path: str | Path | None = None,
    *,
    strict_v2: bool | None = None,
) -> tuple[list[QAPair], DatasetValidationReport]:
    """Load and validate a v1 JSON or v2 JSONL dataset, checking duplicates and slices."""
    dataset_path = Path(path or settings.qa_dataset_path)
    if not dataset_path.exists():
        raise DatasetError(f"QA dataset not found at: {dataset_path}")

    enforce_v2 = (
        strict_v2
        if strict_v2 is not None
        else (dataset_path.suffix.lower() == ".jsonl" or "v2" in dataset_path.stem.lower())
    )
    pairs, fmt = _read_raw_records(dataset_path, strict_v2=enforce_v2)

    if len(pairs) == 0:
        raise DatasetError("QA dataset is empty")

    id_counts = Counter(qa.id for qa in pairs)
    duplicates = sorted(qa_id for qa_id, count in id_counts.items() if count > 1)
    if duplicates:
        raise DatasetError(f"Duplicate QA pair IDs found in dataset: {duplicates}")

    report = DatasetValidationReport(
        path=str(dataset_path),
        format=fmt,
        total_items=len(pairs),
        duplicate_ids=[],
        by_category=dict(sorted(Counter(qa.category for qa in pairs).items())),
        by_language=dict(sorted(Counter(qa.language for qa in pairs).items())),
        by_difficulty=dict(sorted(Counter(qa.difficulty for qa in pairs).items())),
        by_answerable={
            "answerable": sum(1 for qa in pairs if qa.answerable),
            "unanswerable": sum(1 for qa in pairs if not qa.answerable),
        },
    )
    return pairs, report


def load_qa_dataset(path: str | Path | None = None) -> list[QAPair]:
    pairs, report = validate_qa_dataset(path)
    logger.info(f"Loaded {report.total_items} QA pairs from {report.path}")
    return pairs


if __name__ == "__main__":
    pairs = load_qa_dataset()
    print(f"Sample: {pairs[0].model_dump_json(indent=2)}")
