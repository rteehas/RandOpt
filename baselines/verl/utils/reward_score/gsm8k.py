# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import re
from decimal import Decimal, InvalidOperation

_SOLUTION_CLIP_CHARS = 300
_NUMERIC_PATTERN = r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
SCORER_VERSION = "gsm8k_numeric_v2"


def normalize_answer(answer):
    """Return a canonical decimal string for a GSM8K numeric answer."""
    if answer is None:
        return None
    cleaned = str(answer).strip().replace(",", "").replace("$", "")
    try:
        value = Decimal(cleaned)
    except InvalidOperation:
        return cleaned
    if not value.is_finite():
        return None
    if value == 0:
        return "0"
    return format(value.normalize(), "f")


def extract_solution(solution_str, method="strict"):
    assert method in ["strict", "flexible"]

    # Optimization: Regular expression matching on very long strings can be slow.
    # For math problems, the final answer is usually at the end.
    # We only match on the last 300 characters, which is a safe approximation for 300 tokens.
    if len(solution_str) > _SOLUTION_CLIP_CHARS:
        solution_str = solution_str[-_SOLUTION_CLIP_CHARS:]

    if method == "strict":
        # this also tests the formatting of the model
        solutions = re.findall(
            rf"####\s*\$?\s*({_NUMERIC_PATTERN})",
            solution_str,
        )
        if len(solutions) == 0:
            final_answer = None
        else:
            # take the last solution
            final_answer = normalize_answer(solutions[-1])
    elif method == "flexible":
        answers = re.findall(_NUMERIC_PATTERN, solution_str)
        final_answer = normalize_answer(answers[-1]) if answers else None
    return final_answer


def compute_score(solution_str, ground_truth, method="strict", format_score=0.0, score=1.0):
    """The scoring function for GSM8k.

    Reference: Trung, Luong, et al. "Reft: Reasoning with reinforced fine-tuning." Proceedings of the 62nd Annual
    Meeting of the Association for Computational Linguistics (Volume 1: Long Papers). 2024.

    Args:
        solution_str: the solution text
        ground_truth: the ground truth
        method: the method to extract the solution, choices are 'strict' and 'flexible'
        format_score: the score for the format (given when any answer is extracted but incorrect)
        score: the score for the correct answer
    """
    answer = normalize_answer(extract_solution(solution_str=solution_str, method=method))
    truth = normalize_answer(ground_truth)

    if answer is not None and truth is not None and answer == truth:
        reward = score
        acc = 1.0
    elif answer is not None:
        reward = format_score
        acc = 0.0
    else:
        reward = 0
        acc = 0.0

    return {
        "score": reward,
        "acc": acc,
    }
