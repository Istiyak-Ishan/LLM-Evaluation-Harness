import logging

from rich.logging import RichHandler

from llm_eval_harness.config.settings import settings


def setup_logging() -> logging.Logger:
    logging.basicConfig(
        level=settings.log_level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(rich_tracebacks=True, show_path=False)],
    )
    return logging.getLogger("llm_eval_harness")


logger = setup_logging()
