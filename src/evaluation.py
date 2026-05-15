"""
Compare predicted answer to gold answer and alt_ans; compute accuracy.
Do not change this module's location in the project.
"""

import re
import string
from typing import List, Optional


def normalize(text: str) -> str:
    """Lowercase, strip whitespace and punctuation, collapse spaces."""
    text = text.lower().strip()
    # Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def is_correct(
    prediction: str,
    answer: str,
    alt_ans: Optional[List[str]] = None,
) -> bool:
    """
    Check if *prediction* matches the gold answer or any alternative answer.
    Uses normalised substring matching: true if the gold answer appears
    within the prediction, or vice-versa.
    """
    pred_norm = normalize(prediction)
    ans_norm = normalize(answer)

    if not pred_norm or not ans_norm:
        return False

    # Exact match after normalisation
    if pred_norm == ans_norm:
        return True

    # Containment check (prediction contains the gold, or gold contains the prediction)
    if ans_norm in pred_norm or pred_norm in ans_norm:
        return True

    # Check alternative answers
    for alt in alt_ans or []:
        alt_norm = normalize(str(alt))
        if not alt_norm:
            continue
        if pred_norm == alt_norm:
            return True
        if alt_norm in pred_norm or pred_norm in alt_norm:
            return True

    return False


def compute_accuracy(results: List[dict]) -> float:
    """
    Given a list of dicts with keys 'prediction', 'answer', 'alt_ans',
    return fraction correct.
    """
    if not results:
        return 0.0
    correct = sum(
        1 for r in results
        if is_correct(r["prediction"], r["answer"], r.get("alt_ans"))
    )
    return correct / len(results)
