import json
from pathlib import Path

from llm_eval_harness.cache.disk_cache import DiskResponseCache, compute_prompt_hash

CACHE_PATH = Path("data/processed/cache.json")


def _make_key(qa_id: str, with_context: bool) -> str:
    return f"{qa_id}_{'with_context' if with_context else 'no_context'}"


def load_cache() -> dict:
    if not CACHE_PATH.exists():
        return {}
    return json.loads(CACHE_PATH.read_text(encoding="utf-8"))


def save_cache(cache: dict) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")


def get_cached(cache: dict, qa_id: str, with_context: bool):
    key = _make_key(qa_id, with_context)
    return cache.get(key)


def set_cached(cache: dict, qa_id: str, with_context: bool, response_dict: dict) -> None:
    key = _make_key(qa_id, with_context)
    cache[key] = response_dict


__all__ = [
    "DiskResponseCache",
    "compute_prompt_hash",
    "load_cache",
    "save_cache",
    "get_cached",
    "set_cached",
]
