from llm_eval_harness.metrics.calculator import compute_metrics


def make_score(
    qa_id="qa_test",
    category="factual",
    is_correct=True,
    sim_no_ctx=0.5,
    sim_with_ctx=0.8,
    hallucinated=False,
):
    return {
        "qa_id": qa_id,
        "category": category,
        "semantic_similarity_no_context": sim_no_ctx,
        "semantic_similarity_with_context": sim_with_ctx,
        "judge_verdict": {"is_correct": is_correct, "reasoning": "test reasoning"},
        "hallucination": {"hallucinated": hallucinated, "reason": "test reason"},
    }


def test_accuracy_all_correct():
    scores = [make_score(is_correct=True), make_score(is_correct=True)]
    metrics = compute_metrics(scores)
    assert metrics.accuracy == 1.0


def test_accuracy_half_correct():
    scores = [make_score(is_correct=True), make_score(is_correct=False)]
    metrics = compute_metrics(scores)
    assert metrics.accuracy == 0.5


def test_hallucination_rate_only_counts_out_of_context():
    scores = [
        make_score(category="out_of_context", hallucinated=True),
        make_score(category="out_of_context", hallucinated=False),
        make_score(category="factual", hallucinated=True),  # should be ignored
    ]
    metrics = compute_metrics(scores)
    assert metrics.total_out_of_context_questions == 2
    assert metrics.hallucination_rate == 0.5


def test_accuracy_by_category():
    scores = [
        make_score(category="factual", is_correct=True),
        make_score(category="factual", is_correct=True),
        make_score(category="numerical", is_correct=False),
    ]
    metrics = compute_metrics(scores)
    assert metrics.accuracy_by_category["factual"] == 1.0
    assert metrics.accuracy_by_category["numerical"] == 0.0


def test_average_similarity():
    scores = [
        make_score(sim_no_ctx=0.2, sim_with_ctx=0.6),
        make_score(sim_no_ctx=0.4, sim_with_ctx=0.8),
    ]
    metrics = compute_metrics(scores)
    assert metrics.avg_similarity_no_context == 0.3
    assert metrics.avg_similarity_with_context == 0.7


def test_empty_scores_list_does_not_crash():
    metrics = compute_metrics([])
    assert metrics.total_questions == 0
    assert metrics.accuracy == 0.0
