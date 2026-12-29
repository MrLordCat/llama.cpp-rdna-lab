"""GPU adapter memory over a run: scripts/lab/memwatch.ps1 in the background and its CSV.

The sampler reads the Windows "GPU Adapter Memory" counters (memory only; the engine counters slow decode)
once a second and appends rows `t,adapter,dedicated_mb,shared_mb`; RAM rows use the adapters RAM_available and
RAM_committed. The counters are per adapter, so they include every process on the card (a desktop too).
"""

from __future__ import annotations

import csv
import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from . import paths

SCRIPT = paths.ROOT / "scripts" / "lab" / "memwatch.ps1"
# an adapter counts as a discrete card when it held this much at some point of the run
CARD_MIN_DEDICATED_MB = 2000
PINNED_RE = re.compile(r"pinned since the load: (\d+) MiB")


@dataclass(frozen=True)
class Sample:
    t: float
    adapter: str
    dedicated: int
    shared: int


def read_samples(path: str | Path) -> list[Sample]:
    """All rows of a memwatch CSV; a missing file or a torn last row gives what could be read."""
    out: list[Sample] = []
    try:
        with open(path, newline="", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                try:
                    out.append(Sample(float(row["t"]), str(row["adapter"]),
                                      int(row["dedicated_mb"]), int(row["shared_mb"])))
                except (KeyError, TypeError, ValueError):
                    continue
    except OSError:
        return []
    return out


def card_adapters(samples: Iterable[Sample]) -> list[str]:
    """Adapters that look like discrete cards (dedicated above CARD_MIN_DEDICATED_MB at some sample), sorted."""
    top: dict[str, int] = {}
    for s in samples:
        if s.adapter.startswith("RAM_"):
            continue
        top[s.adapter] = max(top.get(s.adapter, 0), s.dedicated)
    return sorted(a for a, v in top.items() if v > CARD_MIN_DEDICATED_MB)


def short_name(adapter: str) -> str:
    """luid_0x00000000_0x00010fca_phys_0 -> 10fca (enough to tell the cards of one machine apart)."""
    parts = adapter.split("_")
    for part in reversed(parts):
        if part.startswith("0x") and part.strip("0x0"):
            return part[2:].lstrip("0") or part
    return adapter


def peaks(samples: Iterable[Sample], t0: float | None = None, t1: float | None = None) -> dict[str, dict[str, int]]:
    """Per card: peak dedicated and shared MB between t0 and t1 (inclusive, open when None)."""
    rows = [s for s in samples if (t0 is None or s.t >= t0) and (t1 is None or s.t <= t1)]
    cards = set(card_adapters(rows))
    out: dict[str, dict[str, int]] = {}
    for s in rows:
        if s.adapter not in cards:
            continue
        pk = out.setdefault(s.adapter, {"dedicated": 0, "shared": 0})
        pk["dedicated"] = max(pk["dedicated"], s.dedicated)
        pk["shared"] = max(pk["shared"], s.shared)
    return out


def at(samples: Iterable[Sample], t: float) -> dict[str, Sample]:
    """The last sample of every adapter at or before t."""
    out: dict[str, Sample] = {}
    for s in samples:
        if s.t <= t and (s.adapter not in out or s.t >= out[s.adapter].t):
            out[s.adapter] = s
    return out


def growth(samples: list[Sample], t_ref: float, t1: float | None = None) -> dict[str, dict[str, int]]:
    """Per card: how far dedicated and shared rose above their values at t_ref (up to t1).

    Shared growth on a full card is WDDM paging the process's memory out to RAM, which is what made the fills
    of R176 crawl; dedicated growth is memory the process allocated after t_ref.
    """
    base = at(samples, t_ref)
    out: dict[str, dict[str, int]] = {}
    for card, pk in peaks([s for s in samples if s.t >= t_ref], None, t1).items():
        b = base.get(card)
        if b is None:
            continue
        out[card] = {"dedicated": max(0, pk["dedicated"] - b.dedicated), "shared": max(0, pk["shared"] - b.shared)}
    return out


def max_shared_growth(samples: list[Sample], t_ref: float) -> int:
    g = growth(samples, t_ref)
    return max((v["shared"] for v in g.values()), default=0)


def demoted(samples: list[Sample], t_ref: float, t1: float | None = None, min_mib: int = 64) -> dict[str, int]:
    """Per card: MiB moved from dedicated to shared after t_ref, i.e. a dedicated drop of min_mib or more met by
    a shared rise within the next two samples (Qwen3.8 at 262K: 14317 -> 13805 dedicated, 2807 -> 3319 shared)."""
    cards = set(card_adapters(samples))
    rows: dict[str, list[Sample]] = {}
    for s in samples:
        if s.adapter in cards and s.t >= t_ref and (t1 is None or s.t <= t1):
            rows.setdefault(s.adapter, []).append(s)
    out: dict[str, int] = {}
    for card, seq in rows.items():
        seq.sort(key=lambda s: s.t)
        moved = 0
        for i in range(1, len(seq)):
            drop = seq[i - 1].dedicated - seq[i].dedicated
            if drop < min_mib:
                continue
            rise = max(s.shared for s in seq[i:i + 3]) - seq[i - 1].shared
            moved += min(drop, max(0, rise))
        out[card] = moved
    return out


def pinned_mib(server_log: str | Path) -> int:
    """MiB of host memory the server says it has pinned since the load (R221: groups of KV cells, the packed KV)."""
    try:
        found = PINNED_RE.findall(Path(server_log).read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return 0
    return max(map(int, found), default=0)


def spill(samples: list[Sample], t_ref: float, full_mib: int | None, t1: float | None = None,
          pinned: int = 0) -> dict[str, int]:
    """Per card: the memory WDDM paged out to RAM since t_ref. On a card whose dedicated use reached full_mib after
    t_ref, all of its shared growth; on the others only what moved from dedicated to shared (demoted). With
    full_mib None every card's shared growth counts.

    The shared counter also holds pinned host memory the process maps for the card: Qwen3.8 at 262K pinned 1064 MiB
    (ROCm_Host) for its prompt graph's f32 mask and ~2 GB more for copies of its context checkpoints, with the cards
    1.5-2 GB below full. The R176 spills that slowed fills and turns all came with the card at 15.6-16.1 GB of 16.2.
    pinned: growth the server has named itself (pinned_mib), taken off the shared growth.
    """
    g = growth(samples, t_ref, t1)
    for v in g.values():
        v["shared"] = max(0, v["shared"] - pinned)
    if full_mib is None:
        return {card: v["shared"] for card, v in g.items()}
    pk = peaks([s for s in samples if s.t >= t_ref], None, t1)
    dm = demoted(samples, t_ref, t1)
    return {card: (v["shared"] if pk.get(card, {}).get("dedicated", 0) >= full_mib else min(v["shared"], dm.get(card, 0)))
            for card, v in g.items()}


def max_spill(samples: list[Sample], t_ref: float, full_mib: int | None, pinned: int = 0) -> int:
    return max(spill(samples, t_ref, full_mib, pinned=pinned).values(), default=0)


class MemWatch:
    """The background sampler of one run. start() returns False where it cannot run (not Windows)."""

    def __init__(self, out_csv: str | Path, interval_ms: int = 1000) -> None:
        self.out = Path(out_csv)
        self.stop_file = self.out.with_suffix(".stop")
        self.interval_ms = int(interval_ms)
        self.proc: subprocess.Popen[bytes] | None = None

    def start(self) -> bool:
        if os.name != "nt" or not SCRIPT.is_file():
            return False
        self.out.parent.mkdir(parents=True, exist_ok=True)
        self.stop_file.unlink(missing_ok=True)
        try:
            self.proc = subprocess.Popen(
                ["pwsh", "-NoProfile", "-File", str(SCRIPT), "-Out", str(self.out), "-Stop", str(self.stop_file),
                 "-IntervalMs", str(self.interval_ms)],
                cwd=str(paths.ROOT), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        except OSError:
            self.proc = None
            return False
        # the first sample takes a moment (Get-Counter); wait for the header and one row
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if len(read_samples(self.out)) > 0:
                break
            time.sleep(0.5)
        return True

    def samples(self) -> list[Sample]:
        return read_samples(self.out)

    def pinned(self) -> int:
        """pinned_mib of the server of this run; its log lies next to the samples."""
        return pinned_mib(self.out.with_name("server.log"))

    def wait_after(self, t: float, timeout: float = 10.0) -> float:
        """The time of the first sweep taken after t, for a reference that already holds what the server allocated last
        (its compute buffers come in the second before it is ready); t itself when no sample comes in time."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            later = [s.t for s in self.samples() if s.t > t]
            if later:
                return min(later)
            time.sleep(0.2)
        return t

    def stop(self, timeout: float = 30.0) -> None:
        if self.proc is None:
            return
        try:
            self.stop_file.write_text("stop", encoding="utf-8")
            self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=10)
        except OSError:
            pass
        finally:
            self.proc = None
            self.stop_file.unlink(missing_ok=True)
