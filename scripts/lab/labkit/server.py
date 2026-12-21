"""llama-server lifecycle: start, readiness with fatal-log detection, graceful stop."""

from __future__ import annotations

import os
import re
import signal
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from . import procs

FATAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ErrorDeviceLost", re.IGNORECASE),
    re.compile(r"VK_ERROR_DEVICE_LOST", re.IGNORECASE),
    re.compile(r"device lost", re.IGNORECASE),
    re.compile(r"hipError", re.IGNORECASE),
    re.compile(r"HIP error", re.IGNORECASE),
    re.compile(
        r"(?:out of memory.*(?:failed to allocate|ErrorOutOfDeviceMemory)|"
        r"(?:failed to allocate|ErrorOutOfDeviceMemory).*out of memory)",
        re.IGNORECASE,
    ),
    re.compile(r"GGML_ASSERT", re.IGNORECASE),
    re.compile(r"Segmentation fault", re.IGNORECASE),
    re.compile(r"unhandled exception", re.IGNORECASE),
)


class ServerFatal(RuntimeError):
    """A fatal pattern appeared in the server log."""

    def __init__(self, line: str) -> None:
        super().__init__(f"fatal server log line: {line}")
        self.line = line


def fatal_line(line: str) -> bool:
    """True when a log line matches one of FATAL_PATTERNS."""
    return any(pattern.search(line) for pattern in FATAL_PATTERNS)


def find_free_port(start: int = 18100, end: int = 18199, host: str = "127.0.0.1") -> int:
    """First port in [start, end] that can be bound on host; raises if none."""
    for port in range(start, end + 1):
        if procs.port_free(host, port):
            return port
    raise RuntimeError(f"no free port in {start}-{end} on {host}")


class Server:
    """One llama-server child process with a log, readiness check and graceful stop."""

    def __init__(
        self,
        argv: list[str],
        env: dict[str, str],
        log_path: str | Path,
        host: str = "127.0.0.1",
        port: int = 18100,
        *,
        load_timeout: float = 900.0,
        settle: float = 3.0,
    ) -> None:
        self.argv = [str(part) for part in argv]
        self.env = dict(env)
        self.log_path = Path(log_path)
        self.host = host
        self.port = int(port)
        self.load_timeout = float(load_timeout)
        self.settle = float(settle)
        self.proc: subprocess.Popen[bytes] | None = None
        self._log_fh: Any = None
        self._log_offset = 0
        self._healthy = False
        self._fatal_seen = False
        self._stop_result: dict[str, Any] | None = None

    # -- lifecycle --------------------------------------------------------- #
    def start(self) -> "Server":
        if self.proc is not None and self.proc.poll() is None:
            raise RuntimeError("server is already running")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_fh = open(self.log_path, "wb")
        creationflags = 0
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        try:
            self.proc = subprocess.Popen(
                self.argv,
                stdin=subprocess.DEVNULL,
                stdout=self._log_fh,
                stderr=subprocess.STDOUT,
                env=self.env,
                creationflags=creationflags,
                close_fds=True,
            )
        except Exception:
            self._log_fh.close()
            self._log_fh = None
            raise
        _windows_job_kill_on_close(self.proc)
        self._log_offset = 0
        self._healthy = False
        self._fatal_seen = False
        self._stop_result = None
        return self

    def __enter__(self) -> "Server":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.stop()
        return False

    def _read_log(self, start: int) -> tuple[str, int]:
        try:
            with open(self.log_path, "rb") as fh:
                fh.seek(start)
                data = fh.read()
        except OSError:
            return "", start
        return data.decode("utf-8", errors="replace"), start + len(data)

    def _health_ok(self) -> bool:
        try:
            with urllib.request.urlopen(
                f"http://{self.host}:{self.port}/health", timeout=2
            ) as resp:
                return resp.status == 200
        except (urllib.error.URLError, OSError, ValueError):
            return False

    def wait_ready(self, timeout: float = 600.0, poll: float = 1.0) -> bool:
        """Wait for GET /health 200; False when the process exits; ServerFatal on fatal log lines."""
        if self.proc is None:
            raise RuntimeError("server has not been started")
        deadline = time.monotonic() + timeout
        while True:
            chunk, self._log_offset = self._read_log(self._log_offset)
            for line in chunk.splitlines():
                if fatal_line(line):
                    self._fatal_seen = True
                    raise ServerFatal(line)
            if self.proc.poll() is not None:
                return False
            if self._health_ok():
                self._healthy = True
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(poll, remaining))

    def fatal_lines(self) -> list[str]:
        """All fatal lines in the log so far (call after each request)."""
        text, _ = self._read_log(0)
        lines = [line for line in text.splitlines() if fatal_line(line)]
        if lines:
            self._fatal_seen = True
        return lines

    def _signal_stop(self, proc: subprocess.Popen[bytes]) -> None:
        if os.name == "nt":
            try:
                proc.send_signal(signal.CTRL_BREAK_EVENT)
            except (OSError, ValueError):
                try:
                    proc.terminate()
                except OSError:
                    pass
        else:
            try:
                proc.terminate()
            except OSError:
                pass

    def _wait_load_for_stop(self) -> None:
        """Before signalling, let a loading server finish (or fail) up to load_timeout."""
        proc = self.proc
        if proc is None or proc.poll() is not None or self._healthy or self._fatal_seen:
            return
        deadline = time.monotonic() + max(0.0, self.load_timeout)
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                return
            if self._health_ok():
                self._healthy = True
                return
            chunk, self._log_offset = self._read_log(self._log_offset)
            if any(fatal_line(line) for line in chunk.splitlines()):
                self._fatal_seen = True
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(1.0, remaining))

    def stop(self, grace: float = 120.0) -> dict[str, Any]:
        """Wait for load, ask the server to leave, hard-kill only after the grace window."""
        if self._stop_result is not None:
            return dict(self._stop_result)
        started = time.monotonic()
        result: dict[str, Any] = {"exit_code": None, "graceful": False, "waited_s": 0.0}
        proc = self.proc
        if proc is None:
            self._close_log()
            result["waited_s"] = round(time.monotonic() - started, 3)
            self._stop_result = result
            return dict(result)
        self._wait_load_for_stop()
        if proc.poll() is None:
            self._signal_stop(proc)
            try:
                proc.wait(timeout=max(0.0, float(grace)))
                result["graceful"] = True
            except subprocess.TimeoutExpired:
                result["graceful"] = False
            if proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
            if proc.poll() is None and os.name == "nt":
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True,
                    check=False,
                )
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
        else:
            # It had already exited before stop(): no force kill was needed.
            result["graceful"] = True
        result["exit_code"] = proc.poll()
        result["waited_s"] = round(time.monotonic() - started, 3)
        self._close_log()
        self._stop_result = result
        if self.settle > 0:
            time.sleep(self.settle)
        return dict(result)

    def _close_log(self) -> None:
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except OSError:
                pass
            self._log_fh = None

    def leftover(self) -> list[tuple[str, int]]:
        """Running processes with this server's PID (empty after a complete stop)."""
        if self.proc is None:
            return []
        pid = self.proc.pid
        names = ("llama-server", Path(self.argv[0]).name)
        return [(name, other) for name, other in procs.running_programs(names) if other == pid]


def _windows_job_kill_on_close(proc: subprocess.Popen[Any]) -> None:
    """Put the child in a job the OS terminates when this process dies (best-effort)."""
    if os.name != "nt":
        return
    try:
        import ctypes
        from ctypes import wintypes

        class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_uint64),
                ("WriteOperationCount", ctypes.c_uint64),
                ("OtherOperationCount", ctypes.c_uint64),
                ("ReadTransferCount", ctypes.c_uint64),
                ("WriteTransferCount", ctypes.c_uint64),
                ("OtherTransferCount", ctypes.c_uint64),
            ]

        class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        kernel32.CreateJobObjectW.restype = ctypes.c_void_p
        kernel32.SetInformationJobObject.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        kernel32.SetInformationJobObject.restype = wintypes.BOOL
        kernel32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel32.CloseHandle.restype = wintypes.BOOL

        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return
        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        info.BasicLimitInformation.LimitFlags = 0x2000
        if not kernel32.SetInformationJobObject(
            job, 9, ctypes.byref(info), ctypes.sizeof(info)
        ):
            kernel32.CloseHandle(job)
            return
        if not kernel32.AssignProcessToJobObject(job, proc._handle):
            kernel32.CloseHandle(job)
            return
        # Keep the handle alive on the proc; closing it is what kills the child.
        proc._labkit_job_handle = job
    except Exception:
        pass
