"""Conservative deterministic GSM8K answer extraction and exact comparison."""
import re
from fractions import Fraction

NUMBER = r'[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)'
VALUE = re.compile(rf'\s*\$?({NUMBER})(?:\s*/\s*({NUMBER}))?\s*[.]?\s*')
BOX = re.compile(r'\\boxed\{([^{}]*)\}')


def parse_number(text):
    match = VALUE.fullmatch(text)
    if not match:
        return None
    numerator = Fraction(match.group(1).replace(',', ''))
    if match.group(2) is None:
        return numerator
    denominator = Fraction(match.group(2).replace(',', ''))
    return numerator / denominator if denominator else None


def reference_number(answer):
    if '####' not in answer:
        raise ValueError('GSM8K reference lacks #### marker')
    result = parse_number(answer.rsplit('####', 1)[1])
    if result is None:
        raise ValueError(f'unsupported reference: {answer.rsplit("####", 1)[1]!r}')
    return result


def response_number(text):
    # Explicit final-answer markers only. Never guess from reasoning numbers.
    matches = []
    for m in re.finditer(r'(?im)^\s*(?:####|final answer\s*:|answer\s*:)\s*([^\n]*)', text):
        value = re.sub(r'^(?:[ \t]*####)+[ \t]*', '', m.group(1))
        matches.append((m.start(), value))
    for m in BOX.finditer(text):
        matches.append((m.start(), m.group(1)))
    for _, candidate in sorted(matches, key=lambda x: x[0], reverse=True):
        number = parse_number(candidate)
        if number is not None:
            return number
    return None


def verify(text, answer):
    value = response_number(text)
    return int(value is not None and value == reference_number(answer))
