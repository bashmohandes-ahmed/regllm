"""Read provisions from a local directory.

Supported files (searched recursively, in sorted order):

* ``*.md`` / ``*.txt`` with a YAML front-matter block holding the provision
  metadata; the body is the provision text.
* ``*.json`` holding one provision object or a list of them.
* ``*.jsonl`` with one provision object per line.

In JSON or YAML front matter a provision may give ``text_ref`` instead of
``text``. Its path is relative to the referring file and must stay inside
the source directory. Fields missing from a file can be supplied through
``defaults`` (for example ``{"jurisdiction": "US"}``).
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from regllm.errors import SchemaError, SourceError
from regllm.schema import Provision
from regllm.sources._util import IGNORED_NAMES

TEXT_SUFFIXES = (".md", ".txt")
JSON_SUFFIXES = (".json", ".jsonl")


class LocalTextAdapter:
    """Reads plain-text, markdown or JSON provisions from a directory."""

    name = "local"

    def __init__(
        self,
        root: str | Path,
        defaults: Mapping[str, Any] | None = None,
        exclude: Sequence[str | Path] = (),
    ) -> None:
        self.root = Path(root)
        self.defaults = dict(defaults or {})
        self.exclude = tuple(Path(path).resolve() for path in exclude)

    def provisions(self) -> Iterator[Provision]:
        if not self.root.is_dir():
            raise SourceError(f"source directory not found: {self.root}")
        files = []
        for p in sorted(self.root.rglob("*")):
            if not p.is_file() or p.name.lower() in IGNORED_NAMES:
                continue
            if any(part.startswith(".") for part in p.relative_to(self.root).parts):
                continue
            resolved = p.resolve()
            if any(resolved.is_relative_to(folder) for folder in self.exclude):
                continue
            files.append(p)
        # Parse JSON first so files used as text_ref targets are not read as
        # provisions in their own right.
        parsed: dict[Path, list[Provision]] = {}
        referenced: set[Path] = set()
        for path in files:
            if path.suffix.lower() in JSON_SUFFIXES:
                parsed[path] = list(self._from_json_file(path, referenced))
        # A text file can itself point at another text file. Defer errors until
        # we know which files are just bodies, even if a body sorts first.
        errors: dict[Path, SourceError] = {}
        for path in files:
            if path.suffix.lower() not in TEXT_SUFFIXES or path.resolve() in referenced:
                continue
            try:
                parsed[path] = [self._from_text_file(path, referenced)]
            except SourceError as exc:
                errors[path] = exc

        seen: dict[str, Path] = {}
        for path in files:
            if path.suffix.lower() in TEXT_SUFFIXES and path.resolve() in referenced:
                continue
            if path in errors:
                raise errors[path]
            for prov in parsed.get(path, []):
                if prov.provision_id in seen:
                    raise SourceError(
                        f"duplicate provision_id {prov.provision_id!r} in {path} "
                        f"(first seen in {seen[prov.provision_id]})"
                    )
                seen[prov.provision_id] = path
                yield prov

    # ------------------------------------------------------------------ helpers

    def _build(self, data: dict[str, Any], path: Path, referenced: set[Path]) -> Provision:
        merged = {**self.defaults, **data}
        # YAML front matter can parse a date or datetime into a date/datetime.
        for name in ("retrieved_at", "timestamp"):
            if isinstance(merged.get(name), date):
                merged[name] = str(merged[name])
        try:
            provision = Provision.from_dict(merged)
        except SchemaError as exc:
            raise SourceError(f"{path}: {exc}") from exc
        # Validate field types before resolving a path or replacing missing text.
        if not provision.text and provision.text_ref:
            target = self._resolve_ref(provision.text_ref, path)
            provision.text = target.read_text(encoding="utf-8-sig").strip()
            referenced.add(target)
        return provision

    def _resolve_ref(self, ref: str, path: Path) -> Path:
        target = (path.parent / ref).resolve()
        if not target.is_relative_to(self.root.resolve()):
            raise SourceError(f"{path}: text_ref {ref!r} points outside {self.root}")
        if not target.is_file():
            raise SourceError(f"{path}: text_ref {ref!r} not found")
        return target

    def _from_text_file(self, path: Path, referenced: set[Path]) -> Provision:
        raw = path.read_text(encoding="utf-8-sig")
        meta: dict[str, Any] = {}
        body = raw
        if raw.startswith("---"):
            parts = raw.split("\n---", 1)
            if len(parts) != 2:
                raise SourceError(f"{path}: front matter starts with '---' but is never closed")
            try:
                loaded = yaml.safe_load(parts[0][3:]) or {}
            except yaml.YAMLError as exc:
                raise SourceError(f"{path}: invalid YAML front matter: {exc}") from exc
            if not isinstance(loaded, dict):
                raise SourceError(f"{path}: front matter must be a mapping")
            meta = loaded
            body = parts[1].split("\n", 1)[1] if "\n" in parts[1] else ""
        body_text = body.strip()
        if "text" not in meta:
            meta["text"] = body_text
        elif body_text:
            front_matter_text = meta["text"]
            if isinstance(front_matter_text, str) and front_matter_text.strip():
                raise SourceError(
                    f"{path}: give the provision text either as 'text:' in the front matter "
                    "or below it, not both"
                )
            if front_matter_text is None or isinstance(front_matter_text, str):
                meta["text"] = body_text
        return self._build(meta, path, referenced)

    def _from_json_file(self, path: Path, referenced: set[Path]) -> Iterator[Provision]:
        text = path.read_text(encoding="utf-8-sig")
        try:
            if path.suffix.lower() == ".jsonl":
                rows = [json.loads(line) for line in text.splitlines() if line.strip()]
            else:
                loaded = json.loads(text)
                rows = loaded if isinstance(loaded, list) else [loaded]
        except json.JSONDecodeError as exc:
            raise SourceError(f"{path}: invalid JSON ({exc.msg})") from exc
        for row in rows:
            if not isinstance(row, dict):
                raise SourceError(f"{path}: each provision must be a JSON object")
            yield self._build(row, path, referenced)
