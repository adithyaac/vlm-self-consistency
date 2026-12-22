"""Statuses: answer score and status from the polar question forms, and the
mapping from CheXbert's codes.

Answer inputs are normalised P(yes) values (p_yes_norm) for each form. Convention
(configs/findings.yaml): yes on positive/paraphrase = present; yes on negative = absent.
"""
import math

STATUSES = ("present", "absent", "uncertain", "not_mentioned")
CHEXBERT_CODES = {1.0: "present", 0.0: "absent", -1.0: "uncertain"}  # blank = not mentioned
HAND_CODES = {"P": "present", "A": "absent", "U": "uncertain", "N": "not_mentioned"}


def answer_score(p_pos: float, p_para: float, p_neg: float) -> float:
    """S(x, f): the model's belief that the finding is present, from 0 to 1."""
    return (p_pos + p_para + (1.0 - p_neg)) / 3.0


def answer_status(p_pos: float, p_para: float, p_neg: float) -> str:
    """present / absent if all three forms point the same way, else unstable."""
    votes = [p_pos >= 0.5, p_para >= 0.5, p_neg < 0.5]  # True = says present
    if all(votes):
        return "present"
    if not any(votes):
        return "absent"
    return "unstable"


def chexbert_status(value) -> str:
    """CheXbert output cell (1, 0, -1 or blank) to a status."""
    try:
        code = float(value)
    except (TypeError, ValueError):
        return "not_mentioned"
    if math.isnan(code):
        return "not_mentioned"
    return CHEXBERT_CODES.get(code, "not_mentioned")
