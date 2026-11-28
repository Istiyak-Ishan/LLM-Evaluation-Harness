import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from llm_eval_harness.providers.base import LLMResponse


def compute_prompt_hash(
    prompt: str,
    system_prompt: str | None = None,
    max_tokens: int | None = None,
) -> str:
    """Compute deterministic SHA-256 hash of prompt inputs."""
    canonical = json.dumps(
        {
            "system_prompt": system_prompt or "",
            "prompt": prompt,
            "max_tokens": max_tokens,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class DiskResponseCache:
    """SQLite-backed disk cache keyed by (provider, model, prompt_hash, temperature)."""

    def __init__(self, cache_dir: str | Path = ".cache/eval_cache") -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.cache_dir / "responses.db"
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            timeout=30.0,
            check_same_thread=False,
        )
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS response_cache (
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    prompt_hash TEXT NOT NULL,
                    temperature REAL NOT NULL,
                    response_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (provider, model, prompt_hash, temperature)
                )
                """
            )
            self._conn.commit()

    @staticmethod
    def _normalize_temp(temperature: float) -> float:
        return round(float(temperature), 6)

    def get(
        self,
        *,
        provider: str,
        model: str,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> LLMResponse | None:
        prompt_hash = compute_prompt_hash(prompt, system_prompt, max_tokens)
        temp_key = self._normalize_temp(temperature)
        with self._lock:
            row = self._conn.execute(
                """
                SELECT response_json
                FROM response_cache
                WHERE provider = ? AND model = ? AND prompt_hash = ? AND temperature = ?
                """,
                (provider, model, prompt_hash, temp_key),
            ).fetchone()
        if row is None:
            return None
        cached_response = LLMResponse.model_validate_json(row[0])
        return cached_response.model_copy(update={"cached": True, "latency_ms": 0.0})

    def set(
        self,
        *,
        provider: str,
        model: str,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        response: LLMResponse,
    ) -> None:
        prompt_hash = compute_prompt_hash(prompt, system_prompt, max_tokens)
        temp_key = self._normalize_temp(temperature)
        stored = response.model_copy(update={"cached": False})
        created_at = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO response_cache
                    (provider, model, prompt_hash, temperature, response_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    provider,
                    model,
                    prompt_hash,
                    temp_key,
                    stored.model_dump_json(),
                    created_at,
                ),
            )
            self._conn.commit()

    def count(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM response_cache").fetchone()
        return int(row[0]) if row else 0

    def clear(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM response_cache")
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "DiskResponseCache":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
