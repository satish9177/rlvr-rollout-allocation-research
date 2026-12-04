"""Exact final-answer grading with a separate literal formatting diagnostic."""

from dataclasses import dataclass
from fractions import Fraction
import re

VERSION = 'phase4d-exact-arithmetic-answer-v1'
NUMBER = r'(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+'
TOKEN = re.compile(rf'(?:{NUMBER})|[-+*/()]')
MARKER = re.compile(r'(?i)^(?:the\s+)?(?:final\s+answer|answer|result)\s*(?::|\bis\b)\s*(.+)$')
BOXED = re.compile(r'\\boxed\s*\{([^{}]+)\}')
FORMAT = re.compile(r'Answer: [+-]?[0-9]+(?:/[1-9][0-9]*)?')
UNWRAP = re.compile(r'\*\*([^*]+)\*\*|__([^_]+)__|`([^`]+)`|\$([^$]+)\$')
OPERATORS = str.maketrans({'−': '-', '×': '*', '÷': '/', '–': '-'})
VULGAR = str.maketrans({'½': '(1/2)', '⅓': '(1/3)', '⅔': '(2/3)', '¼': '(1/4)', '¾': '(3/4)',
                        '⅕': '(1/5)', '⅖': '(2/5)', '⅗': '(3/5)', '⅘': '(4/5)'})
TEX_FRACTION = re.compile(r'\\(?:d|t)?frac\s*\{([+-]?[0-9]+)\}\s*\{([+-]?[0-9]+)\}')


def expression(text):
    if re.search(r'[0-9]\s+(?=[0-9])', text):
        raise ValueError('Ambiguous spaced digits')
    text = TEX_FRACTION.sub(r'((\1)/(\2))', text.translate(OPERATORS).translate(VULGAR))
    compact = re.sub(r'\s+', '', text)
    tokens = TOKEN.findall(compact)
    if len(compact) > 256 or not tokens or ''.join(tokens) != compact or len(tokens) > 64:
        raise ValueError('Invalid exact arithmetic expression')
    offset = 0

    def consume():
        nonlocal offset
        if offset == len(tokens):
            raise ValueError('Incomplete expression')
        token = tokens[offset]
        offset += 1
        return token

    def atom():
        token = consume()
        if token in ('+', '-'):
            value = atom()
            return value if token == '+' else -value
        if token == '(':
            value = combine(0)
            if consume() != ')':
                raise ValueError('Unbalanced parentheses')
            return value
        if not re.fullmatch(NUMBER, token):
            raise ValueError('Expected number')
        return Fraction(token.replace(',', ''))

    def combine(prec):
        left = atom()
        while offset < len(tokens):
            operator = tokens[offset]
            priority = {'+': 1, '-': 1, '*': 2, '/': 2}.get(operator, 0)
            if priority <= prec:
                break
            consume()
            right = combine(priority)
            if operator == '+':
                left += right
            elif operator == '-':
                left -= right
            elif operator == '*':
                left *= right
            else:
                left /= right
        return left

    value = combine(0)
    if offset != len(tokens):
        raise ValueError('Extra arithmetic tokens')
    return value


def parse_claim(text):
    body = text.strip().rstrip('.!').strip()
    if len(body) > 2 and body[0] in '*_' and body[-1] == body[0]:
        body = body[1:-1].strip()
    parts = body.split('=')
    values = [expression(part) for part in parts]
    if any(value != values[0] for value in values[1:]):
        raise ValueError('Contradictory equality')
    return values[-1]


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
    claims, suffix = [], False
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) >= 3 and re.fullmatch(r'```(?:text|math)?', lines[0]) and lines[-1] == '```':
        lines = lines[1:-1]
    try:
        for line in lines:
            line = UNWRAP.sub(lambda m: next(group for group in m.groups() if group is not None), line)
            line = TEX_FRACTION.sub(r'((\1)/(\2))', line)
            marker = MARKER.fullmatch(line)
            boxes = BOXED.findall(line)
            if marker:
                payload = marker[1].strip()
                if boxes and not BOXED.fullmatch(payload.rstrip('.!').rstrip()):
                    raise ValueError('Mixed marked and boxed answers')
                claims.append(parse_claim(boxes[0] if boxes else payload))
            elif boxes:
                if len(boxes) != 1 or not BOXED.fullmatch(line.rstrip('.!').rstrip()):
                    raise ValueError('Ambiguous boxed answer')
                claims.append(parse_claim(boxes[0]))
            elif suffix or len(lines) == 1:
                claims.append(parse_claim(line))
            suffix = bool(claims)
        if not claims:
            return Grade('missing', None, False, compliant)
        if any(value != claims[0] for value in claims[1:]):
            return Grade('contradictory', None, False, compliant)
    except (ValueError, ZeroDivisionError):
        return Grade('invalid', None, False, compliant)
    return Grade('parsed', str(claims[0]), claims[0] == Fraction(expected), compliant)
