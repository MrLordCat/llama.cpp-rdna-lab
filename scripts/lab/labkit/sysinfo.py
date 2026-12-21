"""Read-only machine facts for run records: git, files, driver, events, tuning, sensors.

No GPU access: no Vulkan/ROCm queries, no device discovery and no GPU performance
counters. Registry reads (winreg) and wevtutil event queries are OS-only.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import shlex
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Mapping

from . import jsonio, runenv

TUNING_REL = Path("build_logs") / "lab" / "tuning.json"
_EVENT_NS = "http://schemas.microsoft.com/win/2004/08/events/event"
_SPLIT_RE = re.compile(
    r"^(?P<prefix>.*)-(?P<index>\d{5})-of-(?P<total>\d{5})(?P<suffix>\.gguf)$",
    re.IGNORECASE,
)

def now_iso() -> str:
    """Local time with UTC offset, ISO 8601, second resolution."""
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")

def parse_time(value: str | None) -> dt.datetime | None:
    """Parse an ISO date or datetime (Z allowed, naive means local); None if invalid."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
            day = dt.date.fromisoformat(text)
            parsed = dt.datetime(day.year, day.month, day.day)
        else:
            if text.endswith("Z"):
                text = text[:-1] + "+00:00"
            parsed = dt.datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.astimezone()
    return parsed.astimezone(dt.timezone.utc)

def _mtime_iso(mtime_ns: int) -> str:
    return dt.datetime.fromtimestamp(mtime_ns / 1e9, tz=dt.timezone.utc).isoformat(
        timespec="seconds"
    ).replace("+00:00", "Z")

# --------------------------------------------------------------------------- #
# git
# --------------------------------------------------------------------------- #
def _git(root: str | Path, *args: str) -> tuple[int, bytes] | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.returncode, result.stdout

def git_state(root: str | Path) -> dict[str, Any]:
    """Commit, branch, dirty flag and a content hash of the dirty tree.

    diff_sha256 hashes `git diff HEAD --binary` plus the sorted untracked file
    names, so two dirty checkouts with the same changes compare equal.
    """
    head = _git(root, "rev-parse", "HEAD")
    if head is None:
        return {"error": "git not available"}
    if head[0] != 0 or not head[1].strip():
        return {"error": "git rev-parse HEAD failed"}
    commit = head[1].decode("utf-8", errors="replace").strip()
    short_run = _git(root, "rev-parse", "--short", "HEAD")
    short = short_run[1].decode("utf-8", errors="replace").strip() if short_run and short_run[0] == 0 else commit[:7]
    branch_run = _git(root, "rev-parse", "--abbrev-ref", "HEAD")
    branch = branch_run[1].decode("utf-8", errors="replace").strip() if branch_run and branch_run[0] == 0 else ""
    diff_run = _git(root, "diff", "HEAD", "--binary")
    if diff_run is None or diff_run[0] != 0:
        return {"error": "git diff HEAD failed"}
    diff_bytes = diff_run[1]
    status_run = _git(root, "status", "--porcelain", "--untracked-files=all")
    if status_run is None or status_run[0] != 0:
        return {"error": "git status failed"}
    status_lines = [line for line in status_run[1].splitlines() if line.strip()]
    untracked = sorted(
        line[3:].decode("utf-8", errors="replace")
        for line in status_lines
        if line.startswith(b"?? ")
    )
    digest = hashlib.sha256()
    digest.update(diff_bytes)
    digest.update(b"\n--untracked--\n")
    digest.update("\n".join(untracked).encode("utf-8"))
    return {
        "commit": commit,
        "short": short,
        "dirty": bool(status_lines) or bool(diff_bytes),
        "diff_sha256": digest.hexdigest(),
        "branch": branch,
    }

# --------------------------------------------------------------------------- #
# files, binaries and models
# --------------------------------------------------------------------------- #
def _cache_get(cache: Any, key: tuple[str, int, int]) -> str | None:
    if cache is None:
        return None
    value = cache.get(key)
    if isinstance(value, str) and value:
        return value
    return None

def _cache_put(cache: Any, key: tuple[str, int, int], digest: str) -> None:
    if cache is None:
        return
    if hasattr(cache, "put"):
        cache.put(key, digest)
    else:
        cache[key] = digest

def file_fingerprint(
    path: str | Path, cache: Any = None
) -> dict[str, Any]:
    """Size, mtime (UTC ISO) and sha256 of one file; cache is keyed by (abs path, size, mtime_ns)."""
    target = Path(path)
    stat = target.stat()
    key = (os.path.abspath(str(target)), int(stat.st_size), int(stat.st_mtime_ns))
    digest = _cache_get(cache, key)
    if digest is None:
        hasher = hashlib.sha256()
        with open(target, "rb") as fh:
            for block in iter(lambda: fh.read(1024 * 1024), b""):
                hasher.update(block)
        digest = hasher.hexdigest()
        _cache_put(cache, key, digest)
    return {
        "path": str(target),
        "bytes": int(stat.st_size),
        "mtime": _mtime_iso(stat.st_mtime_ns),
        "sha256": digest,
    }

def binary_fingerprint(binary: str | Path, cache: Any = None) -> dict[str, Any]:
    """Fingerprint of an executable and every *.dll next to it, plus one combined sha256."""
    exe_path = Path(binary)
    try:
        exe = file_fingerprint(exe_path, cache)
    except OSError as exc:
        return {
            "binary": str(exe_path),
            "exe": None,
            "dlls": [],
            "combined_sha256": None,
            "error": str(exc),
        }
    try:
        siblings = sorted(
            (entry for entry in exe_path.parent.glob("*.dll") if entry.is_file()),
            key=lambda entry: entry.name.lower(),
        )
    except OSError:
        siblings = []
    dlls: list[dict[str, Any]] = []
    for dll in siblings:
        try:
            dlls.append(file_fingerprint(dll, cache))
        except OSError as exc:
            dlls.append({
                "path": str(dll), "bytes": None, "mtime": None,
                "sha256": None, "error": str(exc),
            })
    combined = hashlib.sha256()
    combined.update(f"{exe_path.name}:{exe['sha256']}\n".encode("utf-8"))
    for entry in dlls:
        # dlls are already sorted by name, so the combined hash is order-stable
        combined.update(
            f"{Path(entry['path']).name}:{entry.get('sha256') or ''}\n".encode("utf-8")
        )
    return {
        "binary": str(exe_path),
        "exe": exe,
        "dlls": dlls,
        "combined_sha256": combined.hexdigest(),
    }

def model_fingerprint(model_path: str | Path) -> dict[str, Any]:
    """Size and mtime of a GGUF model (all shards for split files); no hashing."""
    path = Path(model_path)
    match = _SPLIT_RE.match(path.name)
    files: list[Path]
    if match:
        total = int(match.group("total"))
        files = [
            path.parent
            / f"{match.group('prefix')}-{index:05d}-of-{total:05d}{match.group('suffix')}"
            for index in range(1, total + 1)
        ]
    else:
        files = [path]
    shards: list[dict[str, Any]] = []
    total_bytes = 0
    first_mtime: str | None = None
    for file in files:
        try:
            stat = file.stat()
        except OSError:
            shards.append({"path": str(file), "bytes": None, "mtime": None})
            continue
        mtime = _mtime_iso(stat.st_mtime_ns)
        shards.append({"path": str(file), "bytes": int(stat.st_size), "mtime": mtime})
        total_bytes += int(stat.st_size)
        if first_mtime is None:
            first_mtime = mtime
    if len(files) == 1 and shards[0]["bytes"] is None:
        return {"path": str(path), "bytes": None, "mtime": None, "shards": []}
    return {
        "path": str(path),
        "bytes": total_bytes,
        "mtime": first_mtime,
        "shards": shards,
    }

# --------------------------------------------------------------------------- #
# display driver (registry only, no ADL/ADLX)
# --------------------------------------------------------------------------- #
_DISPLAY_CLASS_KEY = (
    r"SYSTEM\CurrentControlSet\Control\Class"
    r"\{4d36e968-e325-11ce-bfc1-08002be10318}"
)
_DRIVER_FIELDS = (
    "DriverDesc", "DriverVersion", "DriverDate", "RadeonSoftwareVersion", "ReleaseVersion",
)

def _reg_text(value: Any) -> str | None:
    if isinstance(value, bytes):
        text = value.decode("utf-16-le", errors="ignore")
    elif value is None:
        return None
    else:
        text = str(value)
    text = text.rstrip("\x00").strip()
    return text or None

def _driver_date_key(text: str | None) -> tuple[int, int, int]:
    if not text:
        return (0, 0, 0)
    value = str(text).strip()
    for fmt in ("%m-%d-%Y", "%Y-%m-%d", "%m/%d/%Y"):
        try:
            day = dt.datetime.strptime(value, fmt).date()
            return (day.year, day.month, day.day)
        except ValueError:
            continue
    return (0, 0, 0)

def _driver_summary(entries: list[dict[str, Any]]) -> dict[str, Any]:
    def describe(entry: dict[str, Any]) -> dict[str, Any]:
        return {
            "gpu": entry.get("DriverDesc"),
            "driver_version": entry.get("DriverVersion"),
            "driver_date": entry.get("DriverDate"),
            "radeon_software": entry.get("RadeonSoftwareVersion") or entry.get("ReleaseVersion"),
        }

    def newest(items: list[dict[str, Any]]) -> dict[str, Any]:
        return max(items, key=lambda e: (_driver_date_key(e.get("DriverDate")), str(e.get("key", ""))))

    rx_entries = [
        entry for entry in entries
        if "rx 9070" in (entry.get("DriverDesc") or "").lower()
    ]
    if rx_entries:
        return describe(newest(rx_entries))
    amd_entries = [
        entry for entry in entries
        if "amd" in (entry.get("DriverDesc") or "").lower()
        or "radeon" in (entry.get("DriverDesc") or "").lower()
        or entry.get("RadeonSoftwareVersion")
    ]
    if amd_entries:
        return describe(newest(amd_entries))
    return {}

def driver_info() -> dict[str, Any]:
    """Display-class registry entries and a current-driver summary (Windows only)."""
    if os.name != "nt":
        return {"error": "not windows"}
    try:
        import winreg
    except ImportError:
        return {"error": "not windows"}
    entries: list[dict[str, Any]] = []
    try:
        root = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _DISPLAY_CLASS_KEY)
    except OSError as exc:
        return {"entries": [], "summary": {}, "error": f"cannot open registry key: {exc}"}
    try:
        try:
            subkey_count = winreg.QueryInfoKey(root)[0]
        except OSError:
            subkey_count = 0
        for index in range(subkey_count):
            try:
                name = winreg.EnumKey(root, index)
            except OSError:
                continue
            if not re.fullmatch(r"\d{4}", name):
                continue
            try:
                key = winreg.OpenKey(root, name)
            except OSError:
                # unreadable (usually PermissionError) device keys are skipped
                continue
            with key:
                entry: dict[str, Any] = {"key": name}
                for field in _DRIVER_FIELDS:
                    try:
                        raw = winreg.QueryValueEx(key, field)[0]
                    except OSError:
                        continue
                    text = _reg_text(raw)
                    if text is not None:
                        entry[field] = text
                if len(entry) > 1:
                    entries.append(entry)
    finally:
        try:
            root.Close()
        except OSError:
            pass
    return {"entries": entries, "summary": _driver_summary(entries)}

# --------------------------------------------------------------------------- #
# system event log (wevtutil)
# --------------------------------------------------------------------------- #
_EVENT_PROVIDERS = (
    "Provider[@Name='Microsoft-Windows-WHEA-Logger']",
    "(Provider[@Name='Microsoft-Windows-Kernel-Power'] and EventID=41)",
    "(Provider[@Name='BugCheck'] and EventID=1001)",
    "(Provider[@Name='Display'] and EventID=4101)",
    "Provider[@Name='amdkmdag']",
)

def _xpath_time(value: dt.datetime) -> str:
    utc = value.astimezone(dt.timezone.utc)
    return utc.strftime("%Y-%m-%dT%H:%M:%S.") + f"{utc.microsecond // 1000:03d}Z"

def event_xpath(since: dt.datetime, until: dt.datetime | None = None) -> str:
    """XPath selecting our providers in the given time window."""
    times = [f"TimeCreated[@SystemTime>='{_xpath_time(since)}']"]
    if until is not None:
        times.append(f"TimeCreated[@SystemTime<='{_xpath_time(until)}']")
    providers = " or ".join(_EVENT_PROVIDERS)
    return f"*[System[({providers}) and {' and '.join(times)}]]"

def _event_text(node: ET.Element | None) -> str | None:
    if node is None or node.text is None:
        return None
    return node.text.strip()

def _event_to_dict(event: ET.Element) -> dict[str, Any]:
    ns = {"e": _EVENT_NS}
    system = event.find("e:System", ns)
    provider: str | None = None
    event_id: Any = None
    level: Any = None
    time_text: str | None = None
    if system is not None:
        provider_node = system.find("e:Provider", ns)
        provider = provider_node.get("Name") if provider_node is not None else None
        raw_id = _event_text(system.find("e:EventID", ns))
        event_id = int(raw_id) if raw_id and raw_id.isdigit() else raw_id
        raw_level = _event_text(system.find("e:Level", ns))
        level = int(raw_level) if raw_level and raw_level.isdigit() else raw_level
        time_node = system.find("e:TimeCreated", ns)
        time_text = time_node.get("SystemTime") if time_node is not None else None
    message = _event_text(event.find("e:RenderingInfo/e:Message", ns))
    if not message:
        parts = [
            (node.text or "").strip()
            for node in event.findall("e:EventData/e:Data", ns)
            if node.text
        ]
        message = " ".join(parts)
    message = re.sub(r"\s+", " ", message or "").strip()[:300]
    return {
        "time": time_text,
        "provider": provider,
        "event_id": event_id,
        "level": level,
        "message": message,
    }

def parse_events_xml(text: str) -> list[dict[str, Any]]:
    """Parse concatenated rendered <Event> XML fragments from wevtutil."""
    cleaned = re.sub(r"<\?xml[^>]*\?>", "", text or "").strip()
    if not cleaned:
        return []
    elements: list[ET.Element] = []
    try:
        root = ET.fromstring(f"<Events>{cleaned}</Events>")
        elements = list(root)
    except ET.ParseError:
        for chunk in re.split(r"(?=<Event\b)", cleaned):
            chunk = chunk.strip()
            if not chunk:
                continue
            try:
                elements.append(ET.fromstring(chunk))
            except ET.ParseError:
                continue
    return [_event_to_dict(element) for element in elements]

def system_events(
    since_iso: str, until_iso: str | None = None, max_events: int = 50
) -> list[dict[str, Any]]:
    """WHEA, Kernel-Power 41, BugCheck 1001, Display 4101 and amdkmdag events since since_iso.

    Returns [] when there are none, or [{'error': ...}] when the query fails;
    it never raises.
    """
    try:
        if os.name != "nt":
            return [{"error": "not windows"}]
        since = parse_time(since_iso)
        if since is None:
            return [{"error": f"invalid since time: {since_iso!r}"}]
        until: dt.datetime | None = None
        if until_iso is not None:
            until = parse_time(until_iso)
            if until is None:
                return [{"error": f"invalid until time: {until_iso!r}"}]
        count = max(1, int(max_events))
        xpath = event_xpath(since, until)
        command = [
            "wevtutil", "qe", "System",
            f"/q:{xpath}", "/f:RenderedXml", f"/c:{count}", "/rd:true",
        ]
        try:
            result = subprocess.run(command, capture_output=True, timeout=60, check=False)
        except (OSError, subprocess.SubprocessError) as exc:
            return [{"error": f"wevtutil failed: {exc}"}]
        if result.returncode != 0:
            stderr = result.stderr.decode("utf-8", errors="replace").strip()
            return [{"error": f"wevtutil exit {result.returncode}: {stderr[:300]}"}]
        stdout = result.stdout.decode("utf-8", errors="replace")
        return parse_events_xml(stdout)[:count]
    except Exception as exc:  # never raise from an event query
        return [{"error": f"system_events failed: {exc}"}]

# --------------------------------------------------------------------------- #
# tuning state and sensors
# --------------------------------------------------------------------------- #
def tuning_path(root: str | Path) -> Path:
    return Path(root) / TUNING_REL

def tuning_state(root: str | Path) -> dict[str, Any]:
    """Machine tuning state from build_logs/lab/tuning.json ('unknown' when missing)."""
    path = tuning_path(root)
    source = TUNING_REL.as_posix()
    if not path.is_file():
        return {"state": "unknown", "source": f"missing {source}"}
    try:
        data = jsonio.read_json(path)
    except (OSError, ValueError) as exc:
        return {"state": "unknown", "source": f"unreadable {source}: {exc}"}
    if not isinstance(data, dict):
        return {"state": "unknown", "source": f"invalid {source}"}
    result = dict(data)
    result["state"] = str(result.get("state") or "unknown")
    result.setdefault("since", None)
    result.setdefault("note", "")
    result["source"] = source
    return result

def set_tuning_state(root: str | Path, state: str, note: str = "") -> dict[str, Any]:
    """Write the tuning state; since is kept when the state itself does not change."""
    name = str(state).strip()
    if not name:
        raise ValueError("tuning state must not be empty")
    existing = tuning_state(root)
    since = existing.get("since") if existing.get("state") == name else None
    payload = {
        "state": name,
        "since": since or now_iso(),
        "note": str(note or ""),
    }
    jsonio.write_json(tuning_path(root), payload)
    return {**payload, "source": TUNING_REL.as_posix()}

def _split_command(raw: str) -> list[str]:
    text = raw.strip()
    if text.startswith("["):
        value = json.loads(text)
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise ValueError("LAB_SENSOR_CMD JSON must be a list of strings")
        return value
    tokens = shlex.split(text, posix=(os.name != "nt"))
    if os.name == "nt":
        tokens = [
            token[1:-1]
            if len(token) >= 2 and token[0] == token[-1] and token[0] in "\"'"
            else token
            for token in tokens
        ]
    return tokens

def sensors_before_run() -> dict[str, Any]:
    """Run the optional LAB_SENSOR_CMD reader and return its JSON output.

    Call this only before a run starts: GPU counters read during a run halve
    decode (D159). A command is a shell-like string or a JSON list of strings.
    """
    raw = os.environ.get("LAB_SENSOR_CMD", "").strip()
    if not raw:
        return {"available": False, "reason": "no sensor reader configured (set LAB_SENSOR_CMD)"}
    source = "LAB_SENSOR_CMD"
    try:
        command = _split_command(raw)
        if not command:
            return {"available": False, "source": source, "error": "LAB_SENSOR_CMD is empty"}
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            check=False,
        )
        if result.returncode != 0:
            return {
                "available": False,
                "source": source,
                "error": f"exit code {result.returncode}: {result.stderr.strip()[:200]}",
            }
        data = json.loads(result.stdout)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return {"available": False, "source": source, "error": str(exc)}
    output = dict(data) if isinstance(data, dict) else {"value": data}
    output["available"] = True
    output["source"] = source
    return output

# --------------------------------------------------------------------------- #
# recorded environment
# --------------------------------------------------------------------------- #
ENV_PREFIXES = ("GGML_", "LLAMA_", "HIP_", "ROCM_", "HSA_", "AMD_", "VK_")
ENV_EXACT = ("PYTHONIOENCODING",)

def _allowed_env_key(key: str) -> bool:
    upper = key.upper()
    return upper in ENV_EXACT or any(upper.startswith(prefix) for prefix in ENV_PREFIXES)

def recorded_env(
    env: Mapping[str, str] | None, base: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """Allow-listed child env: GGML_/LLAMA_/HIP_/ROCM_/HSA_/AMD_/VK_ and PATH prepends only."""
    env_map = {str(key): str(value) for key, value in (env or {}).items()}
    base_map = os.environ if base is None else base
    variables = {
        key: env_map[key]
        for key in sorted(env_map)
        if _allowed_env_key(key)
    }
    path_prepended: list[str] = []
    if any(key.upper() == "PATH" for key in env_map):
        diff = runenv.env_diff(base_map, env_map)
        path_prepended = [str(entry) for entry in diff.get("path_prepended", [])]
    return {"vars": variables, "path_prepended": path_prepended}

