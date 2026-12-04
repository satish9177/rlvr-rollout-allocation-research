"""Exact statement-level grading: every claim after the answer marker must be true arithmetic.

V2 keeps the V1 expression grammar and adds, after an ``Answer:`` marker, multi-statement payloads,
``mod``/``modulo`` reductions, congruences, ``is`` as equality, ``x =`` solutions, a small fixed set of
restatement phrases, template brackets and echoed instruction sentences. Any unrecognized word,
false statement or disagreeing final claim fails the whole response. Nothing is extracted from prose.
"""

from dataclasses import dataclass
from fractions import Fraction
import re

from arithmetic_v1 import BOXED, FORMAT, OPERATORS, TEX_FRACTION, UNWRAP, expression

VERSION = 'phase5c-exact-arithmetic-statements-v2'
MARKER = re.compile(r'(?i)\b(?:final\s+answer|answer)\s*:')
ECHOES = ('an exact fraction is allowed', 'do not include any explanation')
CONNECTOR = re.compile(r'(?i)^(?:and|so|thus|therefore|hence|since|then|which\s+gives|giving)\s+')
CLAIM = re.compile(r'(?i)^(?:the\s+)?(?:least\s+nonnegative\s+|final\s+)?'
                   r'(?:remainder|answer|result|value(?:\s+of\s+x)?|solution)\s+(?:is|=)\s+(.+)$')
CONGRUENCE = re.compile(r'^(.+?)≡(.+?)\(mod(?:ulo)?(.+?)\)$')
SPLIT = re.compile(r'(?i)\.(?=\s|$)|;|,\s+|\s+and\s+|\n')


class Invalid(ValueError):
    pass


def integer(value):
    if value.denominator != 1:
        raise Invalid('Modular arithmetic requires integers')
    return value.numerator


def term(text):
    """One side of an equality: an expression, optionally reduced by a single ``mod m``."""
    parts = re.split(r'(?i)\s*\b(?:mod|modulo)\b\s*', text.strip())
    if len(parts) == 1:
        return expression(parts[0])
    if len(parts) != 2 or not all(parts):
        raise Invalid('Ambiguous modular reduction')
    value, modulus = integer(expression(parts[0])), integer(expression(parts[1]))
    if modulus <= 0:
        raise Invalid('Modulus must be positive')
    return Fraction(value % modulus)


def statement(text):
    """Return (value, is_claim) for one true statement, or raise."""
    text = CONNECTOR.sub('', text.strip())
    if text.lower() in ECHOES:
        return None
    claim = CLAIM.fullmatch(text)
    if claim:
        return statement(claim[1])[0], True
    congruence = CONGRUENCE.fullmatch(re.sub(r'\s+', '', text))
    if congruence or '≡' in text:
        if not congruence:
            raise Invalid('Malformed congruence')
        left, right = expression(congruence[1]), expression(congruence[2])
        modulus = integer(expression(congruence[3].strip()))
        if modulus <= 0 or (integer(left) - integer(right)) % modulus:
            raise Invalid('False congruence')
        return right, True
    sides = re.split(r'=|\s+is\s+', text)
    if len(sides) > 1 and re.fullmatch(r'\s*x\s*', sides[0]):
        values = [term(side) for side in sides[1:]]
        is_claim = True
    else:
        values = [term(side) for side in sides]
        is_claim = len(sides) == 1
    if any(value != values[0] for value in values[1:]):
        raise Invalid('False equality')
    return values[-1], is_claim


def statements(payload):
    """Split a payload into statements, validating parenthetical justifications separately."""
    inner = []

    def hold(match):
        if re.fullmatch(r'(?i)\s*mod(?:ulo)?\s+[^()]+', match[1]):
            return match[0]  # A congruence modulus, not a justification.
        inner.append(match[1])
        return ' '
    outer = re.sub(r'\(([^()]*[A-Za-z=][^()]*)\)', hold, payload)
    return ([p for p in SPLIT.split(outer) if p and p.strip()],
            [p for block in inner for p in SPLIT.split(block) if p and p.strip()])


@dataclass(frozen=True)
class Grade:
    status: str
    value: str | None
    correct: bool
    compliant: bool


def grade(text, expected):
    compliant = bool(FORMAT.fullmatch(text.strip()))
    if len(text) > 4096:
        return Grade('too-long', None, False, compliant)
    body = TEX_FRACTION.sub(r'((\1)/(\2))', text.translate(OPERATORS))
    body = BOXED.sub(r' \1 ', body)
    body = UNWRAP.sub(lambda m: next(group for group in m.groups() if group is not None), body)
    body = re.sub(r'<([^<>]*)>', r' \1 ', body)
    body = re.sub(r'(?m)^\s*```(?:text|math)?\s*$', '', body)
    marker = MARKER.search(body)
    if marker:
        payload = MARKER.sub('\n', body[marker.end():])
    elif len([line for line in body.splitlines() if line.strip()]) == 1:
        payload = body
    else:
        return Grade('missing', None, False, compliant)
    try:
        pieces, justifications = statements(payload)
        outer = [r for r in map(statement, pieces) if r is not None]
        for piece in justifications:  # Parenthetical work must be true but never supplies the answer.
            statement(piece)
        if not outer:
            return Grade('missing', None, False, compliant)
        claims = [value for value, is_claim in outer if is_claim] + [outer[-1][0]]
    except (ValueError, ZeroDivisionError):
        return Grade('invalid', None, False, compliant)
    if any(value != claims[0] for value in claims[1:]):
        return Grade('contradictory', None, False, compliant)
    return Grade('parsed', str(claims[0]), claims[0] == Fraction(expected), compliant)
