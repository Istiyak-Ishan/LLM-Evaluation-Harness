from llm_eval_harness.scoring.semantic_similarity import compute_similarity


def test_identical_text_scores_near_one():
    score = compute_similarity("The sky is blue", "The sky is blue")
    assert score > 0.99


def test_similar_meaning_scores_high():
    score = compute_similarity("330 meters", "The tower is 330 meters tall")
    assert score > 0.5


def test_unrelated_text_scores_low():
    score = compute_similarity("330 meters", "I like pizza on Fridays")
    assert score < 0.3


def test_similarity_score_is_bounded():
    score = compute_similarity("apple", "banana")
    assert -1.0 <= score <= 1.0
