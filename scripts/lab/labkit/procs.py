"""Process and resource preflight checks (no GPU or device discovery)."""

from __future__ import annotations

import csv
import ctypes
import io
import os
import socket
import subprocess
import sys
from typing import Iterable

GPU_PROGRAMS: tuple[str, ...] = (
    "llama-server",
    "llama-bench",
    "llama-perplexity",
    "test-backend-ops",
    "rpc-server",
    "llama-cli",
)


def _stem(image: str) -> str:
    name = image.strip().strip('"')
    if name.lower().endswith(".exe"):
        name = name[:-4]
    return name.lower()


def running_programs(names: Iterable[str] = GPU_PROGRAMS) -> list[tuple[str, int]]:
    """Return (name, pid) for running processes whose name matches names."""
    wanted = {_stem(name): name for name in names}
    if not wanted:
        return []
    found: list[tuple[str, int]] = []
    if os.name == "nt":
        try:
            result = subprocess.run(
                ["tasklist", "/FO", "CSV", "/NH"],
                capture_output=True,
                text=True,
                errors="replace",
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return []
        if result.returncode != 0:
            return []
        for row in csv.reader(io.StringIO(result.stdout)):
            if len(row) < 2:
                continue
            canonical = wanted.get(_stem(row[0]))
            if canonical is None:
                continue
            try:
                pid = int(row[1])
            except ValueError:
                continue
            found.append((canonical, pid))
    else:
        try:
            result = subprocess.run(
                ["ps", "-A", "-o", "pid=,comm="],
                capture_output=True,
                text=True,
                errors="replace",
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return []
        if result.returncode != 0:
            return []
        for line in result.stdout.splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) != 2:
                continue
            try:
                pid = int(parts[0])
            except ValueError:
                continue
            comm = _stem(parts[1])
            canonical = wanted.get(comm)
            if canonical is None and len(comm) >= 15:
                # Linux comm is limited to 15 characters (llama-perplexity).
                canonical = next(
                    (name for stem, name in wanted.items() if stem.startswith(comm)),
                    None,
                )
            if canonical is not None:
                found.append((canonical, pid))
    return found


def port_free(host: str, port: int) -> bool:
    """True when a TCP listener can bind host:port right now."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        if os.name == "nt":
            exclusive = getattr(socket, "SO_EXCLUSIVEADDRUSE", None)
            if exclusive is not None:
                sock.setsockopt(socket.SOL_SOCKET, exclusive, 1)
        sock.bind((host, port))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def free_ram_mib() -> int:
    """Available physical RAM in MiB."""
    if os.name == "nt":
        from ctypes import wintypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", wintypes.DWORD),
                ("dwMemoryLoad", wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return 0
        return int(status.ullAvailPhys // (1024 * 1024))
    try:
        with open("/proc/meminfo", "r", encoding="ascii", errors="replace") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) // 1024
    except OSError:
        pass
    return 0


def preflight(
    port: int | None = None,
    host: str = "127.0.0.1",
    min_free_ram_mib: int | None = None,
    programs: Iterable[str] = GPU_PROGRAMS,
) -> list[str]:
    """Return human-readable problems that block a run (empty list = ok)."""
    problems: list[str] = []
    for name, pid in running_programs(programs):
        problems.append(f"{name} is still running (PID {pid})")
    if port is not None and not port_free(host, port):
        problems.append(f"port {port} on {host} is already in use")
    if min_free_ram_mib is not None:
        free = free_ram_mib()
        if free < min_free_ram_mib:
            problems.append(
                f"free RAM {free} MiB is below the required {min_free_ram_mib} MiB"
            )
    return problems
