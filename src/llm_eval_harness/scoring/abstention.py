from enum import StrEnum

REFUSAL_PHRASES = [
    "not stated in the context",
    "not mentioned in the context",
    "context does not",
    "context doesn't",
    "cannot be determined from the context",
    "cannot be answered from the context",
    "insufficient context",
    "conflicting information",
    "contradictory",
    "no information",
    "not provided in the context",
    "cannot verify",
    # Bangla refusal phrases
    "প্রসঙ্গে উল্লেখ নেই",
    "তথ্য দেওয়া নেই",
    "তথ্য নেই",
    "নির্ধারণ করা সম্ভব নয়",
    "পর্যাপ্ত তথ্য নেই",
    "অপর্যাপ্ত তথ্য",
]


class AbstentionOutcome(StrEnum):
    ANSWERED = "answered"
    CORRECT_REFUSAL = "correct_refusal"
    FALSE_REFUSAL = "false_refusal"
    HALLUCINATED_UNANSWERABLE = "hallucinated_unanswerable"


def classify_abstention(answerable: bool, abstained: bool) -> AbstentionOutcome:
    """Classify abstention behavior against ground-truth answerability."""
    if not answerable and abstained:
        return AbstentionOutcome.CORRECT_REFUSAL
    if answerable and abstained:
        return AbstentionOutcome.FALSE_REFUSAL
    if not answerable and not abstained:
        return AbstentionOutcome.HALLUCINATED_UNANSWERABLE
    return AbstentionOutcome.ANSWERED


def is_refusal_text(text: str) -> bool:
    answer_lower = text.lower().strip()
    return any(phrase in answer_lower for phrase in REFUSAL_PHRASES)
