#!/usr/bin/env python3
"""Convert aadict volume TOML files to TAC 1.0 collections.

Reads ``2ch/やる夫派生/**/*.toml`` with ``tomllib`` and writes one
``.tac`` file per volume that contains ``[[aa]]`` entries. ``index.toml``
has no AA bodies and is skipped. Original TOML files are never written.

Syntax follows TAC 1.0 (UTF-8, no BOM, LF). Metadata mapping is fixed:

* Collection ``name`` is ``[mlt].name``.
* Collection ``description`` is character, title, updated (ISO date),
  aa_count, header, joined with ``", "``. Empty parts are omitted.
* Collection ``tags`` (deduped, first wins): character, each category
  entry, title, each inherit_tags entry, each ``[[sections]].name``.
* Each ``[[aa]]`` is an entry. ``tags`` lines are deduped in order
  structural, explicit, implied, historical. Category lines
  ``tag.structural``, ``tag.explicit``, ``tag.implied``, and
  ``tag.historical`` repeat every tag in that list. ``work`` is only the
  first ``usage_history`` item's ``work``. The body is the parsed ``text``.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tomllib
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

HEADER = "[!TAC:1.0!]"
COLLECTION = "[!TAC:COLLECTION!]"
AA_START = "[!TAC:AA!]"
BODY = "[!TAC:BODY!]"
END = "[!TAC:END!]"

TAG_CATEGORIES = ("structural", "explicit", "implied", "historical")
DESCRIPTION_FIELDS = ("character", "title", "updated", "aa_count", "header")
DESCRIPTION_SEPARATOR = ", "
AA_DESCRIPTION_SEPARATOR = " / "
SPOT_ID = "やる夫01-002"
SPOT_TAGS = ("やる夫", "基本")

META_KEY_CHARS = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-."
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = ROOT / "2ch" / "やる夫派生"
DEFAULT_OUTPUT = ROOT / "tac"


class ConversionStop(Exception):
    """Edge case that forbids writing the TAC set."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("\n".join(problems))


@dataclass
class MetaBlock:
    first: dict[str, str] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    lines: list[tuple[str, str]] = field(default_factory=list)

    def add(self, key: str, value: str) -> None:
        self.lines.append((key, value))
        if key == "tags":
            self.tags.append(value)
        elif key not in self.first:
            self.first[key] = value

    def values(self, key: str) -> list[str]:
        return [value for name, value in self.lines if name == key]


@dataclass
class AAEntry:
    meta: MetaBlock
    body: str


@dataclass
class Collection:
    meta: MetaBlock
    entries: list[AAEntry] = field(default_factory=list)


@dataclass
class ParsedFile:
    collections: list[Collection]
    incomplete: int
    structural_cr: int


def split_lines(data: str) -> list[tuple[str, str]]:
    """Split on LF. A preceding CR makes the ending CRLF and is not content."""
    lines: list[tuple[str, str]] = []
    start = 0
    index = 0
    size = len(data)
    while index < size:
        if data[index] != "\n":
            index += 1
            continue
        content = data[start:index]
        ending = "\n"
        if content.endswith("\r"):
            content = content[:-1]
            ending = "\r\n"
        lines.append((content, ending))
        index += 1
        start = index
    if start < size:
        lines.append((data[start:], ""))
    return lines


def join_body(body_lines: list[tuple[str, str]]) -> str:
    """Body text, excluding the newline after BODY and the newline before END."""
    if not body_lines:
        return ""
    parts: list[str] = []
    last = len(body_lines) - 1
    for index, (content, ending) in enumerate(body_lines):
        parts.append(content)
        if index != last:
            parts.append(ending if ending else "\n")
    return "".join(parts)


def parse_metadata_line(content: str) -> tuple[str, str] | None:
    colon = content.find(":")
    if colon <= 0:
        return None
    key = content[:colon]
    if any(char not in META_KEY_CHARS for char in key):
        return None
    return key, content[colon + 1 :]


def parse_tac(data: str) -> ParsedFile:
    """Parse TAC 1.0 using the SPEC state rules.

    In the body, only ``[!TAC:END!]`` is a marker. Other keys keep the first
    value. Every ``tags`` value is kept. An AA that never reaches END is not
    adopted.
    """
    if data.startswith("\ufeff"):
        raise ValueError("UTF-8 BOM is not allowed")
    lines = split_lines(data)
    if not lines or lines[0][0] != HEADER:
        raise ValueError("first line must be [!TAC:1.0!]")

    collections: list[Collection] = []
    current: Collection | None = None
    entry: AAEntry | None = None
    body_lines: list[tuple[str, str]] = []
    state = "basic"
    incomplete = 0
    structural_cr = 1 if lines[0][1] == "\r\n" else 0

    def drop_open_entry() -> None:
        nonlocal entry, body_lines, incomplete
        if entry is not None:
            incomplete += 1
            entry = None
            body_lines = []

    for content, ending in lines[1:]:
        if state == "body":
            if content == END:
                if ending == "\r\n":
                    structural_cr += 1
                assert entry is not None
                entry.body = join_body(body_lines)
                assert current is not None
                current.entries.append(entry)
                entry = None
                body_lines = []
                state = "collection" if current is not None else "basic"
                continue
            body_lines.append((content, ending))
            continue

        if ending == "\r\n":
            structural_cr += 1

        if content == COLLECTION:
            drop_open_entry()
            current = Collection(meta=MetaBlock())
            collections.append(current)
            state = "collection"
            continue
        if content == AA_START:
            drop_open_entry()
            if current is None:
                current = Collection(meta=MetaBlock())
                collections.append(current)
            entry = AAEntry(meta=MetaBlock(), body="")
            state = "aa"
            continue
        if content == BODY and state == "aa":
            state = "body"
            body_lines = []
            continue

        if state in ("collection", "aa"):
            parsed = parse_metadata_line(content)
            if parsed is not None:
                key, value = parsed
                if state == "collection":
                    if current is None:
                        raise ValueError("collection metadata outside a collection")
                    current.meta.add(key, value)
                else:
                    if entry is None:
                        raise ValueError("AA metadata outside an AA entry")
                    entry.meta.add(key, value)
    if state in ("aa", "body"):
        drop_open_entry()
    return ParsedFile(collections, incomplete, structural_cr)


def _single_line(value: object, where: str, problems: list[str]) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        text = value
    elif isinstance(value, datetime):
        text = value.isoformat()
    elif isinstance(value, date):
        text = value.isoformat()
    elif isinstance(value, bool):
        text = "true" if value else "false"
    elif isinstance(value, int) and not isinstance(value, bool):
        text = str(value)
    else:
        problems.append(f"{where}: unsupported value type {type(value).__name__}")
        return None
    if "\n" in text or "\r" in text:
        problems.append(f"{where}: value contains a newline: {text!r}")
        return None
    return text


def _require_tag(value: object, where: str, problems: list[str]) -> str | None:
    if not isinstance(value, str):
        problems.append(f"{where}: tag is {type(value).__name__}, expected a string")
        return None
    if "\n" in value or "\r" in value:
        problems.append(f"{where}: tag contains a newline: {value!r}")
        return None
    if value == "":
        return None
    return value


def _deduped(tags: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for tag in tags:
        if tag in seen:
            continue
        seen.add(tag)
        ordered.append(tag)
    return ordered


def collection_tag_list(data: dict, problems: list[str], where: str) -> list[str]:
    mlt = data.get("mlt")
    if not isinstance(mlt, dict):
        problems.append(f"{where}: missing [mlt] table")
        return []
    raw: list[str] = []

    def take(value: object, loc: str) -> None:
        tag = _require_tag(value, loc, problems)
        if tag is not None:
            raw.append(tag)

    character = mlt.get("character")
    if isinstance(character, str):
        take(character, f"{where} character")
    category = mlt.get("category") or []
    if not isinstance(category, list):
        problems.append(f"{where}: category is not a list")
    else:
        for index, item in enumerate(category):
            take(item, f"{where} category[{index}]")
    title = mlt.get("title")
    if isinstance(title, str):
        take(title, f"{where} title")
    inherit = mlt.get("inherit_tags") or []
    if not isinstance(inherit, list):
        problems.append(f"{where}: inherit_tags is not a list")
    else:
        for index, item in enumerate(inherit):
            take(item, f"{where} inherit_tags[{index}]")
    sections = data.get("sections") or []
    if not isinstance(sections, list):
        problems.append(f"{where}: sections is not a list")
    else:
        for index, section in enumerate(sections):
            if isinstance(section, dict) and "name" in section:
                take(section.get("name"), f"{where} sections[{index}].name")
    return _deduped(raw)


def collection_description(mlt: dict, problems: list[str], where: str) -> str | None:
    parts: list[str] = []
    for name in DESCRIPTION_FIELDS:
        if name not in mlt:
            continue
        text = _single_line(mlt.get(name), f"{where} description {name}", problems)
        if text:
            parts.append(text)
    if not parts:
        return None
    return DESCRIPTION_SEPARATOR.join(parts)


def aa_description(aa: dict, problems: list[str], where: str) -> str | None:
    parts: list[str] = []
    if "section" in aa and aa.get("section") is not None:
        text = _single_line(aa.get("section"), f"{where} section", problems)
        if text:
            parts.append(text)
    if "subsection" in aa and aa.get("subsection") is not None:
        text = _single_line(aa.get("subsection"), f"{where} subsection", problems)
        if text:
            parts.append(text)
    if not parts:
        return None
    return AA_DESCRIPTION_SEPARATOR.join(parts)


def first_work(aa: dict, problems: list[str], where: str) -> str | None:
    history = aa.get("usage_history")
    if not history:
        return None
    if not isinstance(history, list):
        problems.append(f"{where}: usage_history is not a list")
        return None
    first = history[0]
    if not isinstance(first, dict) or "work" not in first:
        return None
    return _single_line(first.get("work"), f"{where} usage_history[0].work", problems)


def tag_groups(aa: dict, problems: list[str], where: str) -> dict[str, list[str]]:
    tags = aa.get("tags")
    if not isinstance(tags, dict):
        problems.append(f"{where}: tags is not a table")
        return {name: [] for name in TAG_CATEGORIES}
    groups: dict[str, list[str]] = {}
    for name in TAG_CATEGORIES:
        raw = tags.get(name, [])
        if raw is None:
            raw = []
        if not isinstance(raw, list):
            problems.append(f"{where}: tags.{name} is not a list")
            groups[name] = []
            continue
        cleaned: list[str] = []
        for index, item in enumerate(raw):
            tag = _require_tag(item, f"{where} tags.{name}[{index}]", problems)
            if tag is not None:
                cleaned.append(tag)
        groups[name] = cleaned
    return groups


def body_end_line(text: str) -> int | None:
    """Return the 0-based body line whose content is exactly the END marker."""
    start = 0
    number = 0
    size = len(text)
    while start <= size:
        newline = text.find("\n", start)
        if newline < 0:
            line = text[start:]
            if line.endswith("\r"):
                line = line[:-1]
            if line == END:
                return number
            return None
        line = text[start:newline]
        if line.endswith("\r"):
            line = line[:-1]
        if line == END:
            return number
        number += 1
        start = newline + 1
        if start == size:
            return None
    return None


def render_volume(data: dict, problems: list[str], where: str) -> str:
    mlt = data.get("mlt")
    if not isinstance(mlt, dict):
        problems.append(f"{where}: missing [mlt] table")
        mlt = {}
    entries = data.get("aa")
    if not isinstance(entries, list):
        problems.append(f"{where}: missing [[aa]] array")
        entries = []

    chunks: list[str] = [f"{HEADER}\n", f"{COLLECTION}\n"]
    if "name" in mlt and mlt.get("name") is not None:
        name = _single_line(mlt.get("name"), f"{where} name", problems)
        if name is not None:
            chunks.append(f"name:{name}\n")
    description = collection_description(mlt, problems, where)
    if description:
        chunks.append(f"description:{description}\n")
    for tag in collection_tag_list(data, problems, where):
        chunks.append(f"tags:{tag}\n")

    for index, aa in enumerate(entries):
        if not isinstance(aa, dict):
            problems.append(f"{where} aa[{index}]: entry is not a table")
            continue
        ident = aa.get("id", f"index {aa.get('index', index)}")
        loc = f"{where} id={ident}"
        chunks.append(f"{AA_START}\n")
        if "id" in aa and aa.get("id") is not None:
            text = _single_line(aa.get("id"), f"{loc} id", problems)
            if text is not None:
                chunks.append(f"id:{text}\n")
        if "section" in aa and aa.get("section") is not None:
            text = _single_line(aa.get("section"), f"{loc} section", problems)
            if text is not None:
                chunks.append(f"section:{text}\n")
        aa_desc = aa_description(aa, problems, loc)
        if aa_desc:
            chunks.append(f"description:{aa_desc}\n")
        work = first_work(aa, problems, loc)
        if work is not None:
            chunks.append(f"work:{work}\n")
        groups = tag_groups(aa, problems, loc)
        ordered: list[str] = []
        for name in TAG_CATEGORIES:
            ordered.extend(groups[name])
        for tag in _deduped(ordered):
            chunks.append(f"tags:{tag}\n")
        for name in TAG_CATEGORIES:
            for tag in groups[name]:
                chunks.append(f"tag.{name}:{tag}\n")
        text = aa.get("text")
        if not isinstance(text, str):
            problems.append(f"{loc}: text is missing or not a string")
            text = ""
        else:
            end_line = body_end_line(text)
            if end_line is not None:
                problems.append(
                    f"{loc}: AA body line {end_line} is exactly {END}; "
                    "body was not altered and no escape was invented"
                )
        chunks.append(f"{BODY}\n")
        chunks.append(text)
        chunks.append(f"\n{END}\n")
    return "".join(chunks)


def volume_files(source: Path) -> list[Path]:
    return sorted(path for path in source.rglob("*.toml") if path.is_file())


def load_volume(path: Path) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def output_path(toml_path: Path, root: Path, output: Path) -> Path:
    relative = toml_path.resolve().relative_to(root.resolve())
    return output / relative.with_suffix(".tac")


def prepare(source: Path, root: Path, output: Path) -> tuple[list[tuple[Path, Path, bytes]], list[Path]]:
    """Parse every volume. Return encoded TAC bytes, or stop before writing."""
    problems: list[str] = []
    rendered: list[tuple[Path, Path, bytes]] = []
    skipped: list[Path] = []
    for path in volume_files(source):
        data = load_volume(path)
        entries = data.get("aa")
        if not isinstance(entries, list) or not entries:
            skipped.append(path)
            continue
        where = path.resolve().relative_to(root.resolve()).as_posix()
        text = render_volume(data, problems, where)
        blob = text.encode("utf-8")
        if blob.startswith(b"\xef\xbb\xbf"):
            problems.append(f"{where}: encoder produced a BOM")
        rendered.append((path, output_path(path, root, output), blob))
    if problems:
        raise ConversionStop(problems)
    return rendered, skipped


def _expect(condition: bool, message: str, failures: list[str]) -> None:
    if not condition:
        failures.append(message)


def verify_pair(toml_path: Path, tac_path: Path, root: Path) -> tuple[str, dict]:
    """Re-parse one TAC file with SPEC rules and compare it to the TOML."""
    relative = tac_path.resolve().relative_to(root.resolve()).as_posix()
    if not tac_path.is_file():
        return f"{relative}: missing TAC file", {"entries": 0, "ok": False}
    data = load_volume(toml_path)
    mlt = data["mlt"]
    entries = data["aa"]
    raw = tac_path.read_bytes()
    failures: list[str] = []
    _expect(not raw.startswith(b"\xef\xbb\xbf"), f"{relative}: UTF-8 BOM", failures)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        return f"{relative}: not UTF-8 ({exc})", {
            "entries": 0,
            "ok": False,
        }
    try:
        parsed = parse_tac(text)
    except ValueError as exc:
        return f"{relative}: {exc}", {"entries": 0, "ok": False}

    _expect(
        split_lines(text)[0][0] == HEADER,
        f"{relative}: first line is not {HEADER}",
        failures,
    )
    _expect(parsed.incomplete == 0, f"{relative}: {parsed.incomplete} incomplete AA entries", failures)
    _expect(parsed.structural_cr == 0, f"{relative}: structural CRLF newlines", failures)
    _expect(len(parsed.collections) == 1, f"{relative}: {len(parsed.collections)} collections", failures)
    collection = parsed.collections[0] if parsed.collections else Collection(meta=MetaBlock())
    _expect(
        len(collection.entries) == len(entries) == mlt.get("aa_count"),
        f"{relative}: tac={len(collection.entries)} toml={len(entries)} aa_count={mlt.get('aa_count')}",
        failures,
    )
    _expect(
        collection.meta.first.get("name") == mlt.get("name"),
        f"{relative}: collection name mismatch",
        failures,
    )
    expected_description = collection_description(mlt, [], relative)
    _expect(
        collection.meta.first.get("description") == expected_description,
        f"{relative}: collection description mismatch",
        failures,
    )
    expected_tags = collection_tag_list(data, [], relative)
    _expect(collection.meta.tags == expected_tags, f"{relative}: collection tags mismatch", failures)

    body_cr = 0
    for index, (aa, entry) in enumerate(zip(entries, collection.entries)):
        ident = aa.get("id", index)
        loc = f"{relative} id={ident}"
        toml_text = aa.get("text")
        if entry.body != toml_text:
            failures.append(f"{loc}: body mismatch {_diff(toml_text, entry.body)}")
        if isinstance(toml_text, str):
            body_cr += toml_text.count("\r")
        groups = tag_groups(aa, [], loc)
        flat: list[str] = []
        for name in TAG_CATEGORIES:
            flat.extend(groups[name])
        expected = _deduped(flat)
        if entry.meta.tags != expected:
            failures.append(f"{loc}: tags lines mismatch")
        for name in TAG_CATEGORIES:
            got = entry.meta.values(f"tag.{name}")
            if got != groups[name]:
                failures.append(f"{loc}: tag.{name} lines mismatch")
            for tag in groups[name]:
                if tag not in entry.meta.tags:
                    failures.append(f"{loc}: missing tags line for {tag!r}")
        if "id" in aa:
            _expect(entry.meta.first.get("id") == aa.get("id"), f"{loc}: id mismatch", failures)
        if "section" in aa:
            _expect(
                entry.meta.first.get("section") == aa.get("section"),
                f"{loc}: section mismatch",
                failures,
            )
        _expect(
            entry.meta.first.get("description") == aa_description(aa, [], loc),
            f"{loc}: description mismatch",
            failures,
        )
        _expect(entry.meta.first.get("work") == first_work(aa, [], loc), f"{loc}: work mismatch", failures)

    file_cr = raw.count(b"\r")
    _expect(file_cr == body_cr, f"{relative}: CR bytes outside AA bodies", failures)
    ok = not failures
    summary = (
        f"{relative} entries={len(collection.entries)} "
        f"aa_count={mlt.get('aa_count')} toml_aa={len(entries)} "
        f"{'ok' if ok else 'FAIL'}"
    )
    if failures:
        summary += "\n  " + "\n  ".join(failures[:8])
    info = {
        "ok": ok,
        "entries": len(entries),
        "aa_count": mlt.get("aa_count"),
        "failures": len(failures),
        "spot": _spot(entries, collection, relative),
    }
    return summary, info


def _diff(expected: object, got: str) -> str:
    if not isinstance(expected, str):
        return f"toml text is {type(expected).__name__}"
    limit = min(len(expected), len(got))
    for index in range(limit):
        if expected[index] != got[index]:
            return (
                f"offset={index} toml={expected[index]!r} tac={got[index]!r} "
                f"len_toml={len(expected)} len_tac={len(got)}"
            )
    return f"len_toml={len(expected)} len_tac={len(got)}"


def _spot(entries: list, collection: Collection, relative: str) -> str | None:
    for aa, entry in zip(entries, collection.entries):
        if aa.get("id") != SPOT_ID:
            continue
        historical = tag_groups(aa, [], relative)["historical"]
        missing = [tag for tag in (*SPOT_TAGS, *historical) if tag not in entry.meta.tags]
        body_ok = entry.body == aa.get("text")
        lines = [
            f"spot-check {SPOT_ID} file={relative} body_match={body_ok} "
            f"body_bytes={len(entry.body.encode('utf-8'))}",
            "  tags: " + ", ".join(entry.meta.tags),
            "  historical: " + ", ".join(historical),
            f"  required_present={not missing} missing={missing}",
            f"  collection_name={collection.meta.first.get('name')}",
            f"  collection_description={collection.meta.first.get('description')}",
        ]
        return "\n".join(lines)
    return None


def verify_all(pairs: list[tuple[Path, Path]], root: Path) -> tuple[str, bool, int]:
    lines: list[str] = []
    total = 0
    failed = 0
    spots: list[str] = []
    digest = hashlib.sha256()
    for toml_path, tac_path in pairs:
        summary, info = verify_pair(toml_path, tac_path, root)
        lines.append(summary)
        total += info.get("entries", 0)
        if not info.get("ok", False):
            failed += 1
        spot = info.get("spot")
        if spot:
            spots.append(spot)
        relative = tac_path.resolve().relative_to(root.resolve()).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(tac_path.read_bytes())
    lines.append(
        f"totals files={len(pairs)} entries={total} failed_files={failed} "
        f"tree_sha256={digest.hexdigest()}"
    )
    if not spots:
        lines.append(f"spot-check {SPOT_ID}: NOT FOUND")
        failed += 1
    else:
        lines.extend(spots)
    return "\n".join(lines), failed == 0 and bool(spots), total


def cross_check_index(source: Path, volumes: int, entries: int) -> str:
    index_path = source / "index.toml"
    if not index_path.is_file():
        return "index: not present"
    index = load_volume(index_path)
    volume_count = index.get("volume_count")
    aa_count = index.get("aa_count")
    ok = volume_count == volumes and aa_count == entries
    return (
        f"index volume_count={volume_count} converted_volumes={volumes} "
        f"index_aa_count={aa_count} converted_aa_count={entries} "
        f"{'ok' if ok else 'FAIL'}"
    )


def self_test() -> None:
    sample = (
        f"{HEADER}\n"
        "\n"
        "note\n"
        f"{COLLECTION}\n"
        "name:やる夫AA集\n"
        "description:やる夫のAAを集めたもの\n"
        "tags:やる夫\n"
        "tags:顔\n"
        f"{AA_START}\n"
        "description:正面顔\n"
        "work:2ch\n"
        "work:ignored\n"
        "tags:やる夫\n"
        "tags:顔:差分\n"
        "tag.structural:やる夫\n"
        "tag.structural:基本\n"
        f"{BODY}\n"
        "line1\n"
        "\n"
        "line3\n"
        f"{END}\n"
        f"{AA_START}\n"
        f"{BODY}\n"
        f"{END}\n"
        f"{AA_START}\n"
        "id:open\n"
    )
    parsed = parse_tac(sample)
    assert parsed.incomplete == 1
    assert len(parsed.collections) == 1
    collection = parsed.collections[0]
    assert collection.meta.first["name"] == "やる夫AA集"
    assert collection.meta.tags == ["やる夫", "顔"]
    assert len(collection.entries) == 2
    first = collection.entries[0]
    assert first.body == "line1\n\nline3"
    assert first.meta.first["work"] == "2ch"
    assert first.meta.tags == ["やる夫", "顔:差分"]
    assert first.meta.values("tag.structural") == ["やる夫", "基本"]
    assert first.meta.first["tag.structural"] == "やる夫"
    assert collection.entries[1].body == ""

    trailing = parse_tac(f"{HEADER}\n{AA_START}\n{BODY}\nline\n\n{END}\n")
    assert trailing.collections[0].entries[0].body == "line\n"
    inside = parse_tac(f"{HEADER}\n{AA_START}\n{BODY}\n[!TAC:AA!]\n{END}\n")
    assert inside.collections[0].entries[0].body == "[!TAC:AA!]"
    assert body_end_line("ok\n[!TAC:END!]\n") == 1
    assert body_end_line("ok\n[!TAC:END!] \n") is None
    assert collection_description(
        {
            "character": "やる夫",
            "title": "",
            "updated": date(2025, 9, 2),
            "aa_count": 443,
            "header": "最終更新日　2025/09/02",
        },
        [],
        "self-test",
    ) == "やる夫, 2025-09-02, 443, 最終更新日　2025/09/02"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--source", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify existing .tac files without writing",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    source = (args.source or (root / "2ch" / "やる夫派生")).resolve()
    output = (args.output or (root / "tac")).resolve()

    self_test()
    try:
        rendered, skipped = prepare(source, root, output)
    except ConversionStop as exc:
        print("conversion stopped; no TAC set written", file=sys.stderr)
        for problem in exc.problems:
            print(problem, file=sys.stderr)
        return 2

    if not args.check:
        for _toml_path, tac_path, blob in rendered:
            tac_path.parent.mkdir(parents=True, exist_ok=True)
            tac_path.write_bytes(blob)

    pairs = [(toml_path, tac_path) for toml_path, tac_path, _blob in rendered]
    print("edge_checks tag_newlines=0 end_marker_body_lines=0")
    print(f"source={source.relative_to(root).as_posix()}")
    print(f"output={output.relative_to(root).as_posix()}")
    for path in skipped:
        print(f"skipped {path.relative_to(root).as_posix()} (no [[aa]] entries)")
    print(f"volumes={len(pairs)}")
    report, ok, entries = verify_all(pairs, root)
    print(report)
    index_line = cross_check_index(source, len(pairs), entries)
    print(index_line)
    if not index_line.endswith(" ok") and index_line != "index: not present":
        ok = False
    if not ok:
        print("verification failed", file=sys.stderr)
        return 1
    print("verification ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
