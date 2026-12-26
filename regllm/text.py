"""Small, dependency-free text helpers for regulatory prose.

Sentence splitting and word tokens work for any script: English, Portuguese,
Arabic and Japanese text all split and tokenise without errors. The obligation
and definition patterns are English only; for text whose ``language`` is not
English they find nothing, so templates that depend on them are skipped
rather than producing junk.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Abbreviations whose trailing full stop does not end a sentence.
_ABBREVIATIONS = (
    "U.S.",
    "U.S.C.",
    "C.F.R.",
    "U.K.",
    "e.g.",
    "i.e.",
    "etc.",
    "No.",
    "Nos.",
    "Sec.",
    "Secs.",
    "Inc.",
    "Co.",
    "Corp.",
    "Ltd.",
    "Jr.",
    "Mr.",
    "Ms.",
    "Dr.",
    "Art.",
    "para.",
    "v.",
    "vs.",
    "cf.",
    "Pub. L.",
    "Pub.",
    "Fed.",
    "Reg.",
    "Regs.",
    "Ch.",
    "Sch.",
    "arts.",
    "Arts.",
)
# Only protect an abbreviation when it starts a word: otherwise "arts." would
# also match the end of ordinary words such as "parts." and "charts.".
_ABBREVIATION_RE = re.compile(
    r"(?<!\w)(?:"
    + "|".join(re.escape(abbr) for abbr in sorted(_ABBREVIATIONS, key=len, reverse=True))
    + r")"
)
_PLACEHOLDER = "\u0000"
# Quotes and brackets that may close between the end mark and the space, as in
# "... in “section 3(a)(4).” A broker shall ...".
_CLOSERS = "\"')\\]\u201d\u2019\u00bb"
# A full stop, question or exclamation mark (Latin or Arabic ؟) followed by
# space; the split is kept only if the next sentence starts like one. Japanese
# 。！？ end a sentence without any space, unless a closing bracket follows
# (「…とする。」 or （…を除く。）).
_SENTENCE_END = re.compile(
    rf"[.!?\u061f][{_CLOSERS}]*\s+|[\u3002\uff01\uff1f](?![\u300d\u300f\uff09)])\s*"
)
_OPENERS = "\"'([\u201c\u2018\u00ab"
_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")

OBLIGATION_MARKERS = re.compile(
    r"\b(shall not|shall|must not|must|may not|is required to|are required to|"
    r"is prohibited|are prohibited|unlawful)\b",
    re.IGNORECASE,
)

# Straight and typographic quotes; official texts (eCFR, EUR-Lex) use the latter.
_OPEN_Q = "\"'\u201c\u2018"
_CLOSE_Q = "\"'\u201d\u2019"
_ANY_Q = _OPEN_Q + _CLOSE_Q

# Capitalised sentence openers that are not defined terms ("This means that ...").
# Case-sensitive, so acronyms such as "IT system" are still read as terms.
_NOT_A_TERM = r"(?:This|That|It|Such|Nothing|Each|Any|Which)(?![A-Za-z\-])"

_DEFINITION_PATTERNS = (
    # The term "customer" means ...
    re.compile(
        rf"\bthe term[s]?\s+[{_OPEN_Q}]?(?P<term>[^{_ANY_Q}]{{1,80}}?)[{_CLOSE_Q}]?\s+"
        r"(?:shall\s+)?means?\b",
        re.IGNORECASE,
    ),
    # "Customer" means ... / ‘investment firm’ means ...
    re.compile(rf"[{_OPEN_Q}](?P<term>[^{_ANY_Q}]{{1,80}})[{_CLOSE_Q}]\s+(?:shall\s+)?means?\b"),
    # (b)(1) Access device means ...
    re.compile(
        rf"^(?:\([0-9a-zA-Z]{{1,4}}\)\s*)*(?!{_NOT_A_TERM})"
        r"(?P<term>[A-Z][A-Za-z\- ]{1,60}?)\s+means\b"
    ),
)

# Pairs of (pattern, replacement) used to flip the polarity of an obligation.
_NEGATIONS = (
    (re.compile(r"\bshall not\b", re.IGNORECASE), "shall"),
    (re.compile(r"\bmust not\b", re.IGNORECASE), "must"),
    (re.compile(r"\bmay not\b", re.IGNORECASE), "may"),
    (re.compile(r"\bshall\b", re.IGNORECASE), "shall not"),
    (re.compile(r"\bmust\b", re.IGNORECASE), "need not"),
    (re.compile(r"\bis required to\b", re.IGNORECASE), "is not required to"),
    (re.compile(r"\bare required to\b", re.IGNORECASE), "are not required to"),
    (re.compile(r"\bis prohibited\b", re.IGNORECASE), "is not prohibited"),
    (re.compile(r"\bare prohibited\b", re.IGNORECASE), "are not prohibited"),
    (re.compile(r"\bunlawful\b", re.IGNORECASE), "lawful"),
)


def split_paragraphs(text: str) -> list[str]:
    """Split on blank lines and join wrapped lines within a paragraph."""
    paras = []
    for block in _PARAGRAPH_SPLIT.split(text.strip()):
        joined = " ".join(line.strip() for line in block.splitlines() if line.strip())
        if joined:
            paras.append(joined)
    return paras


def _starts_sentence(rest: str) -> bool:
    """True if ``rest`` begins like a new sentence (after one optional opener).

    Upper-case letters in any alphabet count, as do letters of scripts without
    case (Arabic, Japanese); lower-case letters and digits do not.
    """
    if rest[:1] in _OPENERS:
        if rest[:1] == "(":
            return True
        rest = rest[1:]
    ch = rest[:1]
    return bool(ch) and (ch == "(" or ch.isupper() or (ch.isalpha() and not ch.islower()))


def split_sentences(text: str) -> list[str]:
    """Split regulatory text into sentences without breaking on abbreviations."""
    sentences: list[str] = []
    for para in split_paragraphs(text):
        protected = para
        protected = _ABBREVIATION_RE.sub(
            lambda match: match.group().replace(".", _PLACEHOLDER), protected
        )
        start = 0
        parts = []
        for m in _SENTENCE_END.finditer(protected):
            rest = protected[m.end() :]
            if rest and (m.group()[0] in "\u3002\uff01\uff1f" or _starts_sentence(rest)):
                parts.append(protected[start : m.end()])
                start = m.end()
        parts.append(protected[start:])
        for part in parts:
            part = part.replace(_PLACEHOLDER, ".").strip()
            if part:
                sentences.append(part)
    return sentences


def english_patterns_apply(language: str | None) -> bool:
    """Whether the English obligation and definition patterns may be used.

    ``None`` (language not recorded) is treated as English, as before languages
    were recorded.
    """
    return language is None or language == "en"


def obligation_sentences(text: str, language: str | None = None) -> list[str]:
    """Sentences that contain an obligation or prohibition marker (English only)."""
    if not english_patterns_apply(language):
        return []
    return [s for s in split_sentences(text) if OBLIGATION_MARKERS.search(s)]


@dataclass(frozen=True)
class Definition:
    term: str
    sentence: str


def find_definitions(text: str, language: str | None = None) -> list[Definition]:
    """Defined terms and the sentence that defines each, in order of appearance.

    The patterns are English; for any other ``language`` this returns nothing.
    """
    if not english_patterns_apply(language):
        return []
    found: list[Definition] = []
    seen: set[str] = set()
    for sentence in split_sentences(text):
        for pattern in _DEFINITION_PATTERNS:
            match = pattern.search(sentence)
            if match:
                term = match.group("term").strip(" ,;:")
                key = term.lower()
                if term and key not in seen and len(term.split()) <= 8:
                    seen.add(key)
                    found.append(Definition(term=term, sentence=sentence))
                break
    return found


def negate_obligation(sentence: str) -> str | None:
    """Flip the first obligation marker in ``sentence``; ``None`` if there is none.

    Used to build false statements for yes/no compliance checks. Only the first
    marker is flipped so that the result differs from the source in one place.
    """
    if re.match(r"^(?:\([0-9a-zA-Z]{1,4}\)\s*)*No\b", sentence):
        # "No person shall ..." cannot be flipped by touching the modal alone.
        return None
    best: tuple[int, re.Match[str], str] | None = None
    for pattern, replacement in _NEGATIONS:
        match = pattern.search(sentence)
        if match and (best is None or match.start() < best[0]):
            best = (match.start(), match, replacement)
    if best is None:
        return None
    _, match, replacement = best
    original = match.group(0)
    if original.isupper():
        replacement = replacement.upper()
    elif original[:1].isupper():
        replacement = replacement[:1].upper() + replacement[1:]
    return sentence[: match.start()] + replacement + sentence[match.end() :]


def word_tokens(text: str) -> list[str]:
    """Lower-case word tokens in any script.

    Letters and digits of any alphabet form words (Arabic vowel marks stay
    inside their word); each kana or kanji character is a token of its own,
    since Japanese does not separate words with spaces. Self-contained (only
    ``re``) because exported graders embed a copy of this function.
    """
    return re.findall(
        r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]"
        r"|(?:[^\W_\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]"
        r"|[\u064b-\u065f\u0670])+",
        text.lower(),
    )
