import pytest

from llm_eval_harness.data.schema import QAPair
from llm_eval_harness.scoring.llm_judge import _parse_judge_response, judge_answer


class FakeResponse:
    def __init__(self, text: str):
        self.text = text


class FakeGeminiClient:
    """A fake client that returns a pre-set response instead of calling the real API."""

    def __init__(self, canned_text: str):
        self.canned_text = canned_text

    async def aquery(self, prompt: str, context: str = None):
        return FakeResponse(self.canned_text)


def make_qa() -> QAPair:
    return QAPair(
        id="qa_test",
        question="How tall is the tower?",
        context="The tower is 330 meters tall.",
        ground_truth="330 meters",
        category="factual",
    )


def test_parse_correct_verdict():
    raw = "VERDICT: CORRECT\nREASON: The answer matches the ground truth."
    result = _parse_judge_response(raw)
    assert result.is_correct is True
    assert "matches" in result.reasoning


def test_parse_incorrect_verdict():
    raw = "VERDICT: INCORRECT\nREASON: The answer does not match."
    result = _parse_judge_response(raw)
    assert result.is_correct is False


@pytest.mark.asyncio
async def test_judge_answer_with_fake_client_correct():
    fake_client = FakeGeminiClient("VERDICT: CORRECT\nREASON: Matches ground truth.")
    qa = make_qa()
    result = await judge_answer(fake_client, qa, model_answer="330 meters")
    assert result.is_correct is True


@pytest.mark.asyncio
async def test_judge_answer_with_fake_client_incorrect():
    fake_client = FakeGeminiClient("VERDICT: INCORRECT\nREASON: Wrong number.")
    qa = make_qa()
    result = await judge_answer(fake_client, qa, model_answer="400 meters")
    assert result.is_correct is False
