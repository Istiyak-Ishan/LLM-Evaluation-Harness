from llm_eval_harness.scoring.hallucination_detector import detect_hallucination


def test_correct_refusal_is_not_hallucination():
    result = detect_hallucination("out_of_context", "Not stated in the context.")
    assert result.hallucinated is False


def test_making_up_an_answer_is_hallucination():
    result = detect_hallucination("out_of_context", "The answer is 42 meters.")
    assert result.hallucinated is True


def test_non_out_of_context_category_is_skipped():
    result = detect_hallucination("factual", "Some made up nonsense answer")
    assert result.hallucinated is False


def test_case_insensitive_refusal_detection():
    result = detect_hallucination("out_of_context", "NOT STATED IN THE CONTEXT.")
    assert result.hallucinated is False


def test_alternate_refusal_phrasing_detected():
    result = detect_hallucination(
        "out_of_context", "This cannot be determined from the context provided."
    )
    assert result.hallucinated is False
