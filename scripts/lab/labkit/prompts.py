"""Versioned prompt sets from configs/lab/prompts/ and their request options.

A set file is JSON (UTF-8 without BOM, LF) with the keys set, version, description, source, frozen,
defaults and items. Templates (kind "template") are not item lists; load_template reads them.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _find_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "AGENTS.md").is_file():
            return parent
    raise RuntimeError(f"repository root (AGENTS.md) not found above {here}")


ROOT = _find_root()
PROMPTS_DIR = ROOT / "configs" / "lab" / "prompts"

VALID_ROLES = ("system", "user", "assistant")
VALID_LANGS = ("ru", "en", "code", "mixed")


@dataclass(frozen=True)
class PromptItem:
    id: str
    lang: str
    messages: list[dict[str, str]]
    max_tokens: int | None = None
    expected: Any = None
    notes: str | None = None


@dataclass(frozen=True)
class PromptSet:
    set: str
    version: int
    description: str
    defaults: dict[str, Any]
    items: list[PromptItem]
    source: str = ""
    frozen: str = ""
    notes: str | None = None


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _set_path(set_id: str) -> Path:
    if not isinstance(set_id, str) or not set_id or Path(set_id).name != set_id or set_id in (".", ".."):
        raise ValueError(f"invalid prompt set id: {set_id!r}")
    return PROMPTS_DIR / f"{set_id}.json"


def _read_doc(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise ValueError(f"{path.name}: cannot read: {exc}") from exc
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path.name}: invalid JSON: {exc}") from exc
    if not isinstance(doc, dict):
        raise ValueError(f"{path.name}: top level must be an object")
    return doc


def _check_name(doc: dict[str, Any], name: str) -> str:
    set_id = doc.get("set")
    if not isinstance(set_id, str) or not set_id:
        raise ValueError(f"{name}: missing string 'set'")
    if set_id != Path(name).stem:
        raise ValueError(f"{name}: set {set_id!r} does not match the file name")
    return set_id


def _validate_messages(messages: Any, where: str, name: str) -> list[dict[str, str]]:
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"{name}: {where}: messages must be a non-empty list")
    out: list[dict[str, str]] = []
    has_user = False
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise ValueError(f"{name}: {where}: message {i} must be an object")
        role = msg.get("role")
        if role not in VALID_ROLES:
            raise ValueError(f"{name}: {where}: message {i} has invalid role {role!r}")
        content = msg.get("content")
        if not isinstance(content, str):
            raise ValueError(f"{name}: {where}: message {i} content must be a string")
        has_user = has_user or role == "user"
        out.append({"role": role, "content": content})
    if not has_user:
        raise ValueError(f"{name}: {where}: needs at least one user message")
    return out


def _validate_doc(doc: dict[str, Any], name: str) -> PromptSet:
    set_id = _check_name(doc, name)
    if doc.get("kind") == "template":
        raise ValueError(f"{name}: is a template, not a prompt set")
    version = doc.get("version")
    if not _is_int(version) or version < 1:
        raise ValueError(f"{name}: version must be an int >= 1")
    description = doc.get("description")
    if not isinstance(description, str) or not description:
        raise ValueError(f"{name}: missing string 'description'")
    defaults = doc.get("defaults")
    if not isinstance(defaults, dict):
        raise ValueError(f"{name}: defaults must be an object")
    default_max = defaults.get("max_tokens")
    if not _is_int(default_max) or default_max <= 0:
        raise ValueError(f"{name}: defaults.max_tokens must be an int > 0")
    raw_items = doc.get("items")
    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError(f"{name}: items must be a non-empty list")
    items: list[PromptItem] = []
    seen: set[str] = set()
    for raw in raw_items:
        if not isinstance(raw, dict):
            raise ValueError(f"{name}: every item must be an object")
        item_id = raw.get("id")
        if not isinstance(item_id, str) or not item_id:
            raise ValueError(f"{name}: item missing string id")
        if item_id in seen:
            raise ValueError(f"{name}: duplicate item id {item_id!r}")
        seen.add(item_id)
        lang = raw.get("lang")
        if lang not in VALID_LANGS:
            raise ValueError(f"{name}: item {item_id!r}: invalid lang {lang!r}")
        messages = _validate_messages(raw.get("messages"), f"item {item_id!r}", name)
        item_max = raw.get("max_tokens")
        if item_max is not None and (not _is_int(item_max) or item_max <= 0):
            raise ValueError(f"{name}: item {item_id!r}: max_tokens must be an int > 0")
        notes = raw.get("notes")
        if notes is not None and not isinstance(notes, str):
            raise ValueError(f"{name}: item {item_id!r}: notes must be a string")
        items.append(PromptItem(id=item_id, lang=lang, messages=messages, max_tokens=item_max,
                                expected=raw.get("expected"), notes=notes))
    source = doc.get("source", "")
    frozen = doc.get("frozen", "")
    notes = doc.get("notes")
    if not isinstance(source, str) or not isinstance(frozen, str):
        raise ValueError(f"{name}: source and frozen must be strings")
    if notes is not None and not isinstance(notes, str):
        raise ValueError(f"{name}: notes must be a string")
    return PromptSet(set=set_id, version=version, description=description, defaults=defaults, items=items,
                     source=source, frozen=frozen, notes=notes)


def load_set(set_id: str) -> PromptSet:
    path = _set_path(set_id)
    if not path.is_file():
        raise FileNotFoundError(f"prompt set not found: {path}")
    return _validate_doc(_read_doc(path), path.name)


def list_sets() -> list[str]:
    out: list[str] = []
    for path in sorted(PROMPTS_DIR.glob("*.json")):
        try:
            doc = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(doc, dict) and doc.get("kind") != "template" and "items" in doc:
            out.append(str(doc.get("set", path.stem)))
    return sorted(out)


def get_item(set_id: str, item_id: str) -> PromptItem:
    prompt_set = load_set(set_id)
    for item in prompt_set.items:
        if item.id == item_id:
            return item
    raise KeyError(f"{set_id}: no item {item_id!r}")


def request_options(set: PromptSet, item: PromptItem) -> dict[str, Any]:
    opts = copy.deepcopy(set.defaults)
    if item.max_tokens is not None:
        opts["max_tokens"] = item.max_tokens
    return opts


def load_template(set_id: str) -> dict[str, Any]:
    path = _set_path(set_id)
    if not path.is_file():
        raise FileNotFoundError(f"prompt template not found: {path}")
    doc = _read_doc(path)
    _check_name(doc, path.name)
    if doc.get("kind") != "template":
        raise ValueError(f"{path.name}: not a template")
    if isinstance(doc.get("items"), list):
        seen: set[str] = set()
        for i, entry in enumerate(doc["items"]):
            if not isinstance(entry, dict) or not isinstance(entry.get("id"), str) or not entry["id"]:
                raise ValueError(f"{path.name}: item {i} missing string id")
            if entry["id"] in seen:
                raise ValueError(f"{path.name}: duplicate item id {entry['id']!r}")
            seen.add(entry["id"])
            if "position" in entry and entry["position"] not in ("start", "middle"):
                raise ValueError(f"{path.name}: item {entry['id']!r}: bad position {entry['position']!r}")
    return doc
