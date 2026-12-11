"""Answer score and answer status from the three polar question forms.

Inputs are normalised P(yes) values (p_yes_norm) for each form. Convention
(configs/findings.yaml): yes on positive/paraphrase = present; yes on negative = absent.
"""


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
