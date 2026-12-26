"""Cross-jurisdiction crosswalk loader, validator, and staleness checks.

A crosswalk is a human-written YAML or JSON file mapping provisions across
different jurisdictions. ``regllm`` never infers relations itself; it validates
the file structure, checks that every ``provision_id`` exists in the loaded
corpus across distinct jurisdictions, records content hashes for both sides,
and flags stale links when a provision's text changes.
"""

from __future__ import annotations

import datetime
import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from regllm.errors import SchemaError
from regllm.schema import Provision

CROSSWALK_FILE = "crosswalk.json"

ALLOWED_RELATIONS = (
    "equivalent",
    "stricter",
    "narrower",
    "broader",
    "no-equivalent",
)

_LINE_KEY = "__regllm_line__"


class _LineSafeLoader(yaml.SafeLoader):
    """YAML SafeLoader that records 1-based line numbers on mapping dicts."""


def _construct_mapping_with_line(
    loader: yaml.SafeLoader, node: yaml.MappingNode, deep: bool = False
) -> dict[Any, Any]:
    mapping = yaml.SafeLoader.construct_mapping(loader, node, deep=deep)
    mapping[_LINE_KEY] = node.start_mark.line + 1
    return mapping


_LineSafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_mapping_with_line,
)


@dataclass(frozen=True)
class CrosswalkLink:
    source_provision_id: str
    target_provision_id: str
    relation: str
    note: str
    author_role: str
    reviewed: str
    source_hash: str | None = None
    target_hash: str | None = None
    line: int | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("line", None)
        if data["source_hash"] is None:
            data.pop("source_hash")
        if data["target_hash"] is None:
            data.pop("target_hash")
        return data


@dataclass(frozen=True)
class Crosswalk:
    topic: str
    links: list[CrosswalkLink]
    source_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "topic": self.topic,
            "links": [link.to_dict() for link in self.links],
        }


def _loc(path: Path | str | None, line: int | None = None) -> str:
    if path is None:
        return f"line {line}" if line is not None else "crosswalk"
    return f"{path}:{line}" if line is not None else str(path)


def _require_non_empty_str(
    mapping: Mapping[str, Any],
    key: str,
    *,
    path: Path | str | None,
    line: int | None,
) -> str:
    val = mapping.get(key)
    if not isinstance(val, str) or not val.strip():
        raise SchemaError(f"{_loc(path, line)}: {key!r} must be a non-empty string")
    return val.strip()


def _parse_reviewed_date(
    mapping: Mapping[str, Any],
    *,
    path: Path | str | None,
    line: int | None,
) -> str:
    val = mapping.get("reviewed")
    # PyYAML SafeLoader parses unquoted YYYY-MM-DD as datetime.date (not datetime.datetime).
    if isinstance(val, datetime.date) and not isinstance(val, datetime.datetime):
        return val.isoformat()
    if not isinstance(val, str) or not val.strip():
        raise SchemaError(f"{_loc(path, line)}: 'reviewed' must be an ISO 8601 date (YYYY-MM-DD)")
    raw = val.strip()
    try:
        datetime.date.fromisoformat(raw)
    except ValueError as exc:
        raise SchemaError(
            f"{_loc(path, line)}: 'reviewed' must be an ISO 8601 date (YYYY-MM-DD), got {raw!r}"
        ) from exc
    return raw


def _parse_optional_hash(
    mapping: Mapping[str, Any],
    key: str,
    *,
    path: Path | str | None,
    line: int | None,
) -> str | None:
    if key not in mapping or mapping[key] is None:
        return None
    val = mapping[key]
    if not isinstance(val, str) or not val.strip():
        raise SchemaError(f"{_loc(path, line)}: {key!r} must be a non-empty string when set")
    return val.strip()


def _parse_raw_crosswalk(data: Any, *, path: Path | str | None) -> Crosswalk:
    if not isinstance(data, Mapping):
        raise SchemaError(f"{_loc(path)}: crosswalk root must be a mapping")
    root_line = data.get(_LINE_KEY)
    topic = _require_non_empty_str(data, "topic", path=path, line=root_line)

    raw_links = data.get("links")
    if not isinstance(raw_links, list) or not raw_links:
        raise SchemaError(f"{_loc(path, root_line)}: 'links' must be a non-empty list")

    links: list[CrosswalkLink] = []
    for idx, item in enumerate(raw_links, start=1):
        if not isinstance(item, Mapping):
            raise SchemaError(f"{_loc(path, root_line)}: links[{idx}] must be a mapping")
        line = item.get(_LINE_KEY)
        source_id = _require_non_empty_str(item, "source_provision_id", path=path, line=line)
        target_id = _require_non_empty_str(item, "target_provision_id", path=path, line=line)
        relation = _require_non_empty_str(item, "relation", path=path, line=line)
        if relation not in ALLOWED_RELATIONS:
            raise SchemaError(
                f"{_loc(path, line)}: invalid relation {relation!r}; "
                f"expected one of {', '.join(ALLOWED_RELATIONS)}"
            )
        note = _require_non_empty_str(item, "note", path=path, line=line)
        author_role = _require_non_empty_str(item, "author_role", path=path, line=line)
        reviewed = _parse_reviewed_date(item, path=path, line=line)
        source_hash = _parse_optional_hash(item, "source_hash", path=path, line=line)
        target_hash = _parse_optional_hash(item, "target_hash", path=path, line=line)
        links.append(
            CrosswalkLink(
                source_provision_id=source_id,
                target_provision_id=target_id,
                relation=relation,
                note=note,
                author_role=author_role,
                reviewed=reviewed,
                source_hash=source_hash,
                target_hash=target_hash,
                line=line,
            )
        )

    return Crosswalk(topic=topic, links=links, source_path=str(path) if path is not None else None)


def load_crosswalk(path: str | Path) -> Crosswalk:
    """Load and structurally validate a YAML or JSON crosswalk file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise SchemaError(f"{file_path}: crosswalk file not found")
    try:
        text = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SchemaError(f"{file_path}: could not read crosswalk file: {exc}") from exc

    suffix = file_path.suffix.lower()
    if suffix == ".json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise SchemaError(f"{file_path}:{exc.lineno}: invalid JSON ({exc.msg})") from exc
    else:
        try:
            data = yaml.load(text, Loader=_LineSafeLoader)
        except yaml.YAMLError as exc:
            mark = getattr(exc, "problem_mark", None)
            line = mark.line + 1 if mark is not None else None
            raise SchemaError(f"{_loc(file_path, line)}: invalid YAML ({exc})") from exc

    return _parse_raw_crosswalk(data, path=file_path)


def _link_staleness_message(
    link: CrosswalkLink,
    provisions: Mapping[str, Provision],
    path: Path | str | None,
) -> str | None:
    loc = _loc(path, link.line)
    changed: list[str] = []
    src = provisions.get(link.source_provision_id)
    if src is None:
        changed.append(f"missing source {link.source_provision_id!r}")
    elif link.source_hash is not None and src.content_hash != link.source_hash:
        changed.append(f"source {link.source_provision_id!r} hash changed")

    tgt = provisions.get(link.target_provision_id)
    if tgt is None:
        changed.append(f"missing target {link.target_provision_id!r}")
    elif link.target_hash is not None and tgt.content_hash != link.target_hash:
        changed.append(f"target {link.target_provision_id!r} hash changed")

    return f"{loc}: stale crosswalk link ({'; '.join(changed)})" if changed else None


def validate_crosswalk(
    crosswalk: Crosswalk,
    provisions: Mapping[str, Provision],
    *,
    populate_hashes: bool = True,
) -> Crosswalk:
    """Validate crosswalk links against ``provisions`` and record side hashes."""
    path = crosswalk.source_path
    validated_links: list[CrosswalkLink] = []
    for link in crosswalk.links:
        if link.source_provision_id not in provisions:
            raise SchemaError(
                f"{_loc(path, link.line)}: unknown source_provision_id {link.source_provision_id!r}"
            )
        if link.target_provision_id not in provisions:
            raise SchemaError(
                f"{_loc(path, link.line)}: unknown target_provision_id {link.target_provision_id!r}"
            )
        src = provisions[link.source_provision_id]
        tgt = provisions[link.target_provision_id]
        if not src.jurisdiction or not tgt.jurisdiction:
            raise SchemaError(
                f"{_loc(path, link.line)}: both linked provisions must have a jurisdiction"
            )
        if src.jurisdiction == tgt.jurisdiction:
            raise SchemaError(
                f"{_loc(path, link.line)}: crosswalk link must join different jurisdictions "
                f"(both {link.source_provision_id!r} and {link.target_provision_id!r} are "
                f"{src.jurisdiction!r})"
            )
        stale_msg = _link_staleness_message(link, provisions, path)
        if stale_msg is not None:
            raise SchemaError(stale_msg)
        source_hash = (
            link.source_hash
            if link.source_hash is not None or not populate_hashes
            else src.content_hash
        )
        target_hash = (
            link.target_hash
            if link.target_hash is not None or not populate_hashes
            else tgt.content_hash
        )
        validated_links.append(
            CrosswalkLink(
                source_provision_id=link.source_provision_id,
                target_provision_id=link.target_provision_id,
                relation=link.relation,
                note=link.note,
                author_role=link.author_role,
                reviewed=link.reviewed,
                source_hash=source_hash,
                target_hash=target_hash,
                line=link.line,
            )
        )
    return Crosswalk(
        topic=crosswalk.topic,
        links=validated_links,
        source_path=crosswalk.source_path,
    )


def check_crosswalk_staleness(
    crosswalk: Crosswalk,
    provisions: Mapping[str, Provision],
) -> list[str]:
    """Return failure messages for any crosswalk link whose provision text changed."""
    path = crosswalk.source_path
    failures: list[str] = []
    for link in crosswalk.links:
        msg = _link_staleness_message(link, provisions, path)
        if msg is not None:
            failures.append(msg)
    return failures


def check_crosswalk_unhashed(crosswalk: Crosswalk) -> list[str]:
    """Return warning messages for links that record neither side's hash."""
    path = crosswalk.source_path
    return [
        f"{_loc(path, link.line)}: no hashes recorded, run build --crosswalk"
        for link in crosswalk.links
        if link.source_hash is None and link.target_hash is None
    ]


def connected_groups(
    crosswalk: Crosswalk,
    provision_ids: Iterable[str] | None = None,
) -> list[tuple[str, ...]]:
    """Connected groups of provisions joined by crosswalk links.

    Links are treated as undirected, so a chain A-B, B-C puts A, B and C in
    one group even though A and C are not linked directly. Connectivity is
    always computed over the full crosswalk first. When ``provision_ids``
    is given, each resulting group is then restricted to those provisions:
    the chain above restricted to A and C (B absent, e.g. no kept record
    cites it) still groups A with C, while B itself is not returned.
    Provisions in the set with no link to another member form a group of
    one. Without ``provision_ids``, the groups cover every provision named
    by a link.

    Each group is sorted, and the groups are ordered largest first (then by
    their members), so the result does not depend on link order.
    """
    restrict_to = None if provision_ids is None else set(provision_ids)
    ids = {
        provision_id
        for link in crosswalk.links
        for provision_id in (link.source_provision_id, link.target_provision_id)
    }
    if restrict_to is not None:
        ids |= restrict_to

    parent = {provision_id: provision_id for provision_id in ids}

    def find(provision_id: str) -> str:
        root = provision_id
        while parent[root] != root:
            root = parent[root]
        while parent[provision_id] != root:
            parent[provision_id], provision_id = root, parent[provision_id]
        return root

    for link in crosswalk.links:
        source, target = link.source_provision_id, link.target_provision_id
        source_root, target_root = find(source), find(target)
        if source_root != target_root:
            # Keep the smaller id as root so grouping is deterministic
            # whatever order the links arrive in.
            parent[max(source_root, target_root)] = min(source_root, target_root)

    groups: dict[str, list[str]] = {}
    for provision_id in ids:
        if restrict_to is not None and provision_id not in restrict_to:
            # Connectivity through this provision still counts (above); it
            # just is not itself part of the returned groups.
            continue
        groups.setdefault(find(provision_id), []).append(provision_id)
    return sorted(
        (tuple(sorted(members)) for members in groups.values()),
        key=lambda group: (-len(group), group),
    )


def write_crosswalk(path: str | Path, crosswalk: Crosswalk) -> None:
    """Write a crosswalk to JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(crosswalk.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
