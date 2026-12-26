"""Split plain-text regulation into citable units (English, Arabic, Japanese).

Used by the adapters that read user-supplied files or fetched HTML pages for
India, Japan, the UAE and Saudi Arabia. Brazilian (Portuguese) texts have their
own splitter in :mod:`regllm.sources.brazil`.

A text is split at the first kind of heading it contains, in this order:

1. articles: ``Article 5``, ``Article (5): Definitions``, ``ARTICLE 5``, ``Section 5``,
   ``المادة (5)``, ``المادة الخامسة``, ``第五条``, ``第二十四条の二``;
2. rule references at the start of a line: ``GEN 2.2.1``, ``COBS 3.1.1``;
3. Japanese guideline sections: ``Ⅱ－２－１``;
4. numbered paragraphs: ``2``, ``4.1``, ``6.3.2`` (as in MAS notices).

Every unit runs from its heading to the next heading of the same kind.
Structural headings between units (``Chapter Two``, ``الفصل الأول``, ``第二章``)
are left out.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass

from regllm.sources._util import ascii_digits, iter_blocks
from regllm.text import word_tokens

_KANJI_NUM = "一二三四五六七八九十百千〇"
_JA_NUM = f"[{_KANJI_NUM}0-9０-９]+"

# Upper case is common in official PDFs. Lower case stays out: a wrapped line such as
# "article 5." is a reference, not a heading.
ARTICLE_EN = re.compile(
    r"^(?:Article|ARTICLE)\s*(?P<open>[(\[])?\s*(?P<num>\d{1,4}[A-Za-z]?(?:\s?(?:bis|ter))?(?:[-–]\d{1,3})*)"
    r"\s*[)\]]?(?P<sep>\s*[:.\-–—]\s*|\s+|$)(?P<rest>.*)$"
)
SECTION_EN = re.compile(
    r"^(?:Section|SECTION)\s+(?P<num>\d{1,4}(?:[A-Z]{1,2}|[a-z]{1,2})?)(?P<sep>\s*[:.\-–—]\s*|\s+|$)(?P<rest>.*)$"
)
ARTICLE_AR = re.compile(
    r"^(?:ال)?مادة\s*(?P<open>[(\[﴿])?\s*(?P<num>\d{1,4})\s*[)\]﴾]?"
    r"\s*(?P<bis>مكرر(?:ة|اً|ا)?(?:\s*\(\s*\d{1,2}\s*\))?)?\s*[)\]﴾]?"
    r"(?P<sep>\s*[:.\-–—]\s*|\s+|$)(?P<rest>.*)$"
)
ARTICLE_AR_WORD = re.compile(
    r"^(?:ال)?مادة\s+(?P<word>[^\s:.\-–—]+(?:\s+[^\s:.\-–—]+){0,2}?)\s*"
    r"(?:[:.\-–—]\s*(?P<rest>.*))?$"
)
ARTICLE_JA = re.compile(
    rf"^第(?P<num>{_JA_NUM})条(?P<sub>(?:の{_JA_NUM})*)(?:[\s　]+|$)(?P<rest>.*)$"
)
RULE_REF = re.compile(
    r"^(?P<num>[A-Z][A-Z0-9]{1,6}\s+\d{1,3}[A-Z]?(?:\.\d{1,3}[A-Z]?){1,3})(?:\s+|$)(?P<rest>.*)$"
)
SECTION_JA = re.compile(
    r"^(?P<num>[ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ]+(?:[－\-–‐][0-9０-９]{1,3}){0,4})(?:[\s　]+|$)(?P<rest>.*)$"
)
PARAGRAPH = re.compile(r"^(?P<num>\d{1,3}(?:\.\d{1,3}){0,3})\.?(?:\s+|$)(?P<rest>.*)$")

_STRUCTURE = re.compile(
    r"^(?:(?:Chapter|Part|Title|Book|Division)\s+\S+(?:\s+\S+)?$"
    r"|(?:ال)?(?:فصل|باب|قسم|جزء|فرع)\s+\S+(?:\s+\S+)?$"
    rf"|第{_JA_NUM}[編章節款目](?:の{_JA_NUM})*(?:[\s　].{{0,40}})?$)",
    re.IGNORECASE,
)
_CAPTION_JA = re.compile(r"^[（(][^）)]{1,40}[）)]$")
_DELETED = re.compile(
    r"^[\s(\[（]*(?:deleted|repealed|cancelled|削除|ملغا[ةه]|محذوفة)[\s.)\]）]*$", re.IGNORECASE
)

# Arabic ordinals for "المادة الأولى" headings, compared after normalising
# hamza forms, alif maqsura and taa marbuta (see _ar_key).
_AR_UNITS = [
    "",
    "الأولى",
    "الثانية",
    "الثالثة",
    "الرابعة",
    "الخامسة",
    "السادسة",
    "السابعة",
    "الثامنة",
    "التاسعة",
]
_AR_TENS = [
    "",
    "",
    "العشرون",
    "الثلاثون",
    "الأربعون",
    "الخمسون",
    "الستون",
    "السبعون",
    "الثمانون",
    "التسعون",
]


def _ar_key(text: str) -> str:
    text = re.sub(r"[ً-ٰٟـ]", "", text)  # vowel marks, tatweel
    for a, b in (("أ", "ا"), ("إ", "ا"), ("آ", "ا"), ("ى", "ي"), ("ة", "ه")):
        text = text.replace(a, b)
    return " ".join(text.split())


def _ar_ordinals() -> dict[str, int]:
    out = {_ar_key(w): n for n, w in enumerate(_AR_UNITS) if w}
    out[_ar_key("العاشرة")] = 10
    for n in range(11, 20):
        unit = "الحادية" if n == 11 else _AR_UNITS[n - 10]
        out[_ar_key(f"{unit} عشرة")] = n
    for t in range(2, len(_AR_TENS)):
        out[_ar_key(_AR_TENS[t])] = t * 10
        for u in range(1, 10):
            unit = "الحادية" if u == 1 else _AR_UNITS[u]
            out[_ar_key(f"{unit} و{_AR_TENS[t]}")] = t * 10 + u
    return out


AR_ORDINALS = _ar_ordinals()


@dataclass
class Unit:
    """One citable unit: ``kind`` is article, rule, section or paragraph."""

    kind: str
    label: str
    heading: str
    body: str


@dataclass
class _Heading:
    """A heading line: its label and the text after the label."""

    line: str
    label: str
    rest: str

    def end(self) -> int:
        return len(self.line) - len(self.rest)

    def __getitem__(self, key: str) -> str:
        if key != "num":
            raise KeyError(key)
        return self.label


def _article_match(line: str) -> _Heading | None:
    """The heading if ``line`` starts an article in any supported language."""
    line_a = ascii_digits(line)
    m = ARTICLE_EN.match(line_a)
    if m:
        rest = line[m.start("rest") :]
        # "Article 5 of this Law ..." is a sentence, not a heading.
        if not m["open"] and m["sep"].strip() == "" and rest[:1].islower():
            return None
        return _Heading(line, m["num"].replace("–", "-").replace(" ", ""), rest)
    m = SECTION_EN.match(line_a)
    if m and not (m["sep"].strip() == "" and line[m.start("rest") :][:1].islower()):
        return _Heading(line, f"s{m['num']}", line[m.start("rest") :])
    m = ARTICLE_AR.match(line_a)
    if m:
        label = m["num"] + (" مكرر" if m["bis"] else "")
        return _Heading(line, label, line[m.start("rest") :])
    m = ARTICLE_AR_WORD.match(line)
    if m:
        words = m["word"].split()
        for size in (3, 2, 1):
            n = AR_ORDINALS.get(_ar_key(" ".join(words[:size])))
            if n:
                rest = " ".join(x for x in (" ".join(words[size:]), m["rest"] or "") if x)
                return _Heading(line, str(n), line[len(line) - len(rest) :] if rest else "")
        return None
    m = ARTICLE_JA.match(line)
    if m:
        return _Heading(line, f"{m['num']}|{m['sub']}", m["rest"])
    return None


class _Finder:
    """Matches heading lines for :func:`iter_blocks` (digits compared as ASCII)."""

    def __init__(self, pattern: re.Pattern[str] | None) -> None:
        self.pattern = pattern

    def match(self, line: str) -> _Heading | None:
        if self.pattern is None:
            return _article_match(line)
        m = self.pattern.match(ascii_digits(line))
        return _Heading(line, m["num"], line[m.start("rest") :]) if m else None


def _is_caption(rest: str, has_body: bool) -> bool:
    """Whether the text after an article number is a caption rather than text."""
    if not rest or not has_body:
        return False
    if rest[-1:] in ".:;。؛":
        return False
    return len(word_tokens(rest)) <= 10 and len(rest) <= 80


def split_units(text: str) -> tuple[str, list[Unit]]:
    """Split ``text`` into units; returns ``(kind, units)`` (``kind`` is ``""`` if none)."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    finders = [
        ("article", _Finder(None)),
        ("rule", _Finder(RULE_REF)),
        ("section", _Finder(SECTION_JA)),
        ("paragraph", _Finder(PARAGRAPH)),
    ]
    for kind, finder in finders:
        if any(finder.match(ln) for ln in lines):
            return kind, list(_units(kind, finder, lines))
    return "", []


def _units(kind: str, finder: _Finder, lines: list[str]) -> Iterator[Unit]:
    pending_caption = ""
    first = next(i for i, ln in enumerate(lines) if finder.match(ln))
    if kind == "article" and first and _CAPTION_JA.match(lines[first - 1]):
        pending_caption = lines[first - 1][1:-1]
    for m, body in iter_blocks(lines, finder):  # type: ignore[arg-type]
        label = m["num"]
        body_lines = [ln for ln in body.splitlines() if not _STRUCTURE.match(ln.strip())]
        caption, pending_caption = pending_caption, ""
        # A Japanese caption such as （目的） sits on the line before its article.
        if kind == "article" and body_lines and _CAPTION_JA.match(body_lines[-1].strip()):
            pending_caption = body_lines.pop().strip()[1:-1]
        first = body_lines[0] if body_lines else ""
        if kind == "article" and _is_caption(first, len(body_lines) > 1):
            caption = caption or first.strip(" :-–—")
            body_lines = body_lines[1:]
        text = "\n".join(ln for ln in body_lines if ln.strip()).strip()
        if not text or _DELETED.match(text):
            continue
        if kind in ("paragraph", "section") and len(word_tokens(text)) < 4:
            continue  # a bare heading such as "2 Definitions"
        yield Unit(kind, ascii_digits(label) if kind != "article" else label, caption, text)


def article_citation(instrument: str, label: str, language: str) -> str:
    """Citation for an article, in the style of the text's language."""
    if "|" in label:  # Japanese: 第二十四条の二
        num, sub = label.split("|", 1)
        return f"{instrument}第{num}条{sub}"
    if label.startswith("s") and label[1:2].isdigit():
        return f"{instrument}, section {label[1:]}"
    if language == "ar":
        return f"{instrument}، المادة ({label})"
    return f"{instrument}, Article {label}"


def unit_citation(instrument: str, unit: Unit, language: str, paragraph_word: str) -> str:
    if unit.kind == "article":
        return article_citation(instrument, unit.label, language)
    if unit.kind == "rule":
        return f"{instrument}, {unit.label}"
    if language == "ar":
        return f"{instrument}، البند {unit.label}"
    if language == "ja":
        return f"{instrument} {unit.label}"
    return f"{instrument}, {paragraph_word} {unit.label}"


# ------------------------------------------------- --law-text-ships cleaning

_ANNOTATION_LINE = re.compile(
    r"^\s*(?:\*+|notes?\s*[:：]|(?:amended|replaced|added|inserted|substituted)\s+by\b|"
    r"repealed\s+by\b|cancelled\s+by\b|this\s+(?:article|clause|paragraph|item|provision)\s+"
    r"(?:was|has\s+been)\b|ملاحظة|عُ?دِّ?لت|معدلة|استُ?بدلت|أُ?ضيفت|اضيفت|أُ?لغيت|الغيت|حُ?ذفت)",
    re.IGNORECASE,
)
_ANNOTATION_INLINE = re.compile(
    r"\s*\[[^\]]*(?:amend|replac|add|insert|substitut|repeal|cancel|معدل|عدلت|مستبدل|"
    r"استبدلت|مضاف|أضيفت|ملغ)[^\]]*\]"
    r"|\s*\((?:as\s+)?(?:amended|replaced|added|inserted|substituted)\s+by\b[^)]*\)"
    r"|\s*\((?:عدلت|معدلة|مستبدلة|مضافة|أضيفت|استبدلت)[^)]*\)",
    re.IGNORECASE,
)
_PORTAL_CHROME = re.compile(
    r"^(?:download|print|share|back to top|table of contents|legislation details|"
    r"related legislation|تحميل|طباعة|مشاركة|العودة إلى الأعلى|جدول المحتويات|"
    r"تفاصيل التشريع)$",
    re.IGNORECASE,
)


def strip_annotations(text: str) -> str:
    """Remove portal annotations (amendment notes, footnote markers, page chrome).

    Used when the user marks the law's own text as ``ships``: the words of the
    law are free to use, the portal's notes and layout are not.
    """
    out = []
    for line in text.splitlines():
        if _ANNOTATION_LINE.match(line) or _PORTAL_CHROME.match(line.strip()):
            continue
        line = _ANNOTATION_INLINE.sub("", line).strip()
        if line:
            out.append(line)
    return "\n".join(out)
