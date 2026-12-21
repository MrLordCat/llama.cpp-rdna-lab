"""Core labkit tests: no GPU, no llama-server, no model, short timeouts."""

from __future__ import annotations

import hashlib
import json
import os
import socket
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

_LAB_DIR = Path(__file__).resolve().parents[1]
for _entry in (str(_LAB_DIR), str(Path(__file__).resolve().parent)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from labkit import client, compare, jsonio, paths, procs, runenv, server  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


FAKE_SERVER = '''"""Tiny fake llama-server for labkit tests (no GPU, no models)."""
import json
import signal
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(sys.argv[1])
MODE = sys.argv[2] if len(sys.argv) > 2 else "normal"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            if MODE == "fatal":
                self._send(503, {"status": "loading model"})
            else:
                self._send(200, {"status": "ok"})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        if self.path != "/v1/chat/completions":
            self._send(404, {"error": "not found"})
            return
        self._send(200, {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "\u043f\u0440\u0438\u0432\u0435\u0442-42",
                    "reasoning_content": "\u0434\u0443\u043c\u0430\u044e",
                },
                "finish_reason": "stop",
                "logprobs": {"content": [
                    {"token": "\u043f\u0440\u0438\u0432\u0435\u0442", "logprob": -0.5},
                    {"token": "-42", "logprob": -1.25},
                ]},
            }],
            "timings": {
                "prompt_n": 10, "cache_n": 0, "prompt_ms": 20.0,
                "predicted_n": 2, "predicted_ms": 40.0, "total_ms": 60.0,
                "draft_n": 0, "draft_n_accepted": 0,
            },
            "echo_max_tokens": payload.get("max_tokens"),
            "echo_temperature": payload.get("temperature"),
            "echo_messages": payload.get("messages"),
            "echo_cache_prompt": payload.get("cache_prompt"),
            "echo_thinking": payload.get("chat_template_kwargs"),
        })


def _stop(signum, frame):
    raise SystemExit(0)


for _name in ("SIGBREAK", "SIGTERM"):
    _sig = getattr(signal, _name, None)
    if _sig is not None:
        try:
            signal.signal(_sig, _stop)
        except (OSError, ValueError):
            pass

httpd = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
if MODE == "fatal":
    print("ggml_vulkan: ErrorDeviceLost while loading", flush=True)
try:
    httpd.serve_forever(poll_interval=0.1)
except (KeyboardInterrupt, SystemExit):
    pass
finally:
    httpd.server_close()
'''


def _write_fake_server(directory: Path) -> Path:
    path = directory / "fake_server.py"
    _write(path, FAKE_SERVER)
    return path


class PathsTests(unittest.TestCase):
    def test_root_and_upstream(self):
        self.assertTrue((paths.ROOT / "AGENTS.md").is_file())
        self.assertEqual(paths.ROOT, ROOT)
        self.assertEqual(paths.PARENT, ROOT.parent)
        expected = os.environ.get("LAB_UPSTREAM") or os.path.join(ROOT.parent, "llama.cpp-upstream")
        self.assertEqual(paths.UPSTREAM_DIR, Path(os.path.abspath(expected)))

    def test_defaults_return_path_or_none(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            empty_env = {
                key: value
                for key, value in os.environ.items()
                if key not in ("LAB_MINGW_BIN", "VULKAN_SDK", "LAB_ROCM_VENV", "LAB_ROCM_SDK")
            }
            with mock.patch.dict(os.environ, empty_env, clear=True):
                mingw = paths.mingw_bin()
                self.assertEqual(mingw is not None, paths.MINGW_DEFAULT.is_dir())
                if mingw is not None:
                    self.assertEqual(mingw, paths._abs(paths.MINGW_DEFAULT))
                sdk = paths.rocm_sdk()
                self.assertEqual(sdk is not None, (paths.ROCM_VENV_DEFAULT / paths.ROCM_SDK_REL).is_dir())
                if sdk is not None:
                    self.assertEqual(sdk, paths._abs(paths.ROCM_VENV_DEFAULT / paths.ROCM_SDK_REL))
                venv = paths.rocm_venv()
                self.assertEqual(venv is not None, paths.ROCM_VENV_DEFAULT.is_dir())
                vulkan = paths.vulkan_sdk()
                if vulkan is not None:
                    self.assertEqual(vulkan.parent, paths.VULKAN_SDK_ROOT)
                    self.assertTrue(vulkan.is_dir())
                with self.assertRaises(paths.ToolchainError):
                    with mock.patch.dict(os.environ, {"LAB_MINGW_BIN": str(tmp / "missing")}):
                        paths.require_mingw_bin()

    def test_overrides_and_require(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            mingw = tmp / "winlibs" / "bin"
            mingw.mkdir(parents=True)
            sdk = tmp / "sdk" / "_rocm_sdk_devel"
            (sdk / "bin").mkdir(parents=True)
            venv = tmp / "venv"
            (venv / "Lib" / "site-packages").mkdir(parents=True)
            vulkan = tmp / "VulkanSDK" / "1.4.300.0"
            vulkan.mkdir(parents=True)
            env = {
                "LAB_MINGW_BIN": str(mingw),
                "LAB_ROCM_SDK": str(sdk),
                "LAB_ROCM_VENV": str(venv),
                "VULKAN_SDK": str(vulkan),
            }
            with mock.patch.dict(os.environ, env, clear=False):
                self.assertEqual(paths.mingw_bin(), paths._abs(mingw))
                self.assertEqual(paths.require_mingw_bin(), paths._abs(mingw))
                self.assertEqual(paths.rocm_sdk(), paths._abs(sdk))
                self.assertEqual(paths.require_rocm_sdk(), paths._abs(sdk))
                self.assertEqual(paths.rocm_venv(), paths._abs(venv))
                self.assertEqual(paths.require_rocm_venv(), paths._abs(venv))
                self.assertEqual(paths.vulkan_sdk(), paths._abs(vulkan))
                self.assertEqual(paths.require_vulkan_sdk(), paths._abs(vulkan))
            bad = {
                "LAB_MINGW_BIN": str(tmp / "nope"),
                "LAB_ROCM_SDK": str(tmp / "nope"),
                "LAB_ROCM_VENV": str(tmp / "nope"),
                "VULKAN_SDK": str(tmp / "nope"),
            }
            with mock.patch.dict(os.environ, bad, clear=False):
                self.assertIsNone(paths.mingw_bin())
                self.assertIsNone(paths.rocm_sdk())
                self.assertIsNone(paths.rocm_venv())
                self.assertIsNone(paths.vulkan_sdk())
                for func in (
                    paths.require_mingw_bin,
                    paths.require_rocm_sdk,
                    paths.require_rocm_venv,
                    paths.require_vulkan_sdk,
                ):
                    with self.assertRaises(paths.ToolchainError):
                        func()


class RunenvTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.mingw = self.tmp / "winlibs" / "mingw64" / "bin"
        self.mingw.mkdir(parents=True)

    def tearDown(self):
        self._tmp.cleanup()

    def _rocm(self, *, with_compiler: bool = True, bin_name: str = "llama-server.exe"):
        sdk = self.tmp / "rocm102-venv" / "Lib" / "site-packages" / "_rocm_sdk_devel"
        (sdk / "bin").mkdir(parents=True, exist_ok=True)
        (sdk / "lib" / "llvm" / "bin").mkdir(parents=True, exist_ok=True)
        build = self.tmp / "build-rocm102"
        (build / "bin").mkdir(parents=True, exist_ok=True)
        binary = build / "bin" / bin_name
        lines = ["# fake cache", "GGML_HIP:BOOL=ON", "GGML_VULKAN:BOOL=OFF"]
        if with_compiler:
            compiler = (sdk / "lib" / "llvm" / "bin" / "clang++.exe").as_posix()
            lines.insert(1, f"CMAKE_CXX_COMPILER:STRING={compiler}")
        _write(build / "CMakeCache.txt", "\n".join(lines) + "\n")
        return sdk, binary

    def _vulkan(self):
        build = self.tmp / "build-vulkan-gcc16"
        (build / "bin").mkdir(parents=True)
        binary = build / "bin" / "llama-server.exe"
        _write(
            build / "CMakeCache.txt",
            "GGML_HIP:BOOL=OFF\nGGML_VULKAN:BOOL=ON\n"
            f"CMAKE_CXX_COMPILER:STRING={(self.mingw / 'g++.exe').as_posix()}\n",
        )
        return binary

    def _cpu(self):
        build = self.tmp / "build-cpu"
        (build / "bin").mkdir(parents=True)
        binary = build / "bin" / "llama-server.exe"
        _write(build / "CMakeCache.txt", "GGML_HIP:BOOL=OFF\nGGML_VULKAN:BOOL=OFF\n")
        return binary

    def test_classify_build(self):
        with mock.patch.dict(os.environ, {"LAB_MINGW_BIN": str(self.mingw)}):
            _sdk, rocm = self._rocm()
            vulkan = self._vulkan()
            cpu = self._cpu()
            self.assertEqual(runenv.classify_build(rocm), "rocm")
            self.assertEqual(runenv.classify_build(vulkan), "vulkan")
            self.assertEqual(runenv.classify_build(cpu), "cpu")

    def test_no_cache_guess(self):
        for folder, expected in (
            ("build-rocm102", "rocm"),
            ("build-hip", "rocm"),
            ("build-vulkan-gcc16", "vulkan"),
            ("build-cpu", "cpu"),
            ("mystery-build", "unknown"),
        ):
            binary = self.tmp / folder / "bin" / "llama-server.exe"
            self.assertEqual(runenv.classify_build(binary), expected, folder)

    def test_rocm_env(self):
        with mock.patch.dict(os.environ, {"LAB_MINGW_BIN": str(self.mingw)}):
            sdk, binary = self._rocm()
            self.assertEqual(runenv.rocm_sdk_from_cache(binary), sdk)
            old_sdk_entry = str(sdk / "bin").upper() + "\\"
            base = {"Path": os.pathsep.join([old_sdk_entry, r"C:\Windows\system32"]), "KEEP": "keep"}
            before = dict(os.environ)
            env = runenv.runtime_env(binary, base=base)
            self.assertEqual(dict(os.environ), before)
            parts = env["Path"].split(os.pathsep)
            self.assertEqual(Path(parts[0]).resolve(), (sdk / "bin").resolve())
            self.assertEqual(Path(parts[1]).resolve(), self.mingw.resolve())
            self.assertEqual(parts[2:], [r"C:\Windows\system32"])
            self.assertEqual(Path(env["HIP_PATH"]).resolve(), sdk.resolve())
            self.assertEqual(Path(env["ROCM_PATH"]).resolve(), sdk.resolve())
            self.assertEqual(env["KEEP"], "keep")
            self.assertNotIn("GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM", env)
            norms = [runenv._norm_entry(part) for part in parts]
            self.assertNotIn(runenv._norm_entry(str(sdk / "lib" / "llvm" / "bin")), norms)
            self.assertNotIn(runenv._norm_entry(str(self.tmp / "rocm102-venv" / "Scripts")), norms)
            self.assertFalse(any("scripts" in runenv._norm_entry(part).split("/")[-1] for part in parts))

    def test_rocm_sdk_fallback_and_warning(self):
        with mock.patch.dict(os.environ, {"LAB_MINGW_BIN": str(self.mingw)}):
            sdk, binary = self._rocm(with_compiler=False)
            with mock.patch.dict(os.environ, {"LAB_ROCM_SDK": str(sdk)}):
                self.assertEqual(runenv.rocm_sdk_from_cache(binary), sdk)
                env, warnings = runenv.runtime_env_checked(binary, base={"PATH": r"C:\Windows"})
                self.assertEqual(warnings, [])
                self.assertEqual(Path(env["PATH"].split(os.pathsep)[0]).resolve(), (sdk / "bin").resolve())
            with mock.patch.dict(
                os.environ, {"LAB_ROCM_SDK": str(self.tmp / "missing-sdk"), "LAB_ROCM_VENV": str(self.tmp / "no-venv")}
            ):
                self.assertIsNone(runenv.rocm_sdk_from_cache(binary))
                env, warnings = runenv.runtime_env_checked(binary, base={"PATH": r"C:\Windows"})
                self.assertTrue(any("ROCm SDK" in warning for warning in warnings))
                self.assertNotIn("HIP_PATH", env)
                parts = env["PATH"].split(os.pathsep)
                self.assertEqual(Path(parts[0]).resolve(), self.mingw.resolve())

    def test_vulkan_and_cpu_env(self):
        with mock.patch.dict(os.environ, {"LAB_MINGW_BIN": str(self.mingw)}):
            vulkan = self._vulkan()
            base = {"PATH": r"C:\Windows\system32"}
            env, warnings = runenv.runtime_env_checked(vulkan, base=base)
            self.assertEqual(warnings, [])
            parts = env["PATH"].split(os.pathsep)
            self.assertEqual([Path(part).resolve() for part in parts],
                             [self.mingw.resolve(), Path(r"C:\Windows\system32").resolve()])
            self.assertEqual(env["GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM"], "1")
            self.assertNotIn("HIP_PATH", env)
            # An explicit caller value wins.
            env = runenv.runtime_env(vulkan, extra={"GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM": "0"}, base=base)
            self.assertEqual(env["GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM"], "0")

            cpu = self._cpu()
            env, warnings = runenv.runtime_env_checked(cpu, base=base)
            self.assertEqual(warnings, [])
            self.assertEqual(Path(env["PATH"].split(os.pathsep)[0]).resolve(), self.mingw.resolve())
            self.assertNotIn("GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM", env)
            self.assertNotIn("HIP_PATH", env)

    def test_extra_and_removal(self):
        with mock.patch.dict(os.environ, {"LAB_MINGW_BIN": str(self.mingw)}):
            _sdk, binary = self._rocm()
            base = {"PATH": r"C:\Windows", "KEEP": "keep", "TEMP": "t"}
            env = runenv.runtime_env(
                binary, extra={"KEEP": None, "NEW": "x", "HIP_PATH": None, "ROCM_PATH": None}, base=base
            )
            self.assertNotIn("KEEP", env)
            self.assertNotIn("HIP_PATH", env)
            self.assertNotIn("ROCM_PATH", env)
            self.assertEqual(env["NEW"], "x")
            self.assertEqual(env["TEMP"], "t")

            unknown = self.tmp / "mystery" / "bin" / "llama-server.exe"
            env, warnings = runenv.runtime_env_checked(unknown, extra={"NEW": "x"}, base=base)
            self.assertEqual(len(warnings), 1)
            self.assertIn("unknown build backend", warnings[0])
            self.assertEqual(env["NEW"], "x")
            self.assertEqual(env["PATH"], r"C:\Windows")

    def test_missing_mingw_warned(self):
        with mock.patch.dict(os.environ, {"LAB_MINGW_BIN": str(self.tmp / "missing-mingw")}):
            cpu = self._cpu()
            env, warnings = runenv.runtime_env_checked(cpu, base={"PATH": r"C:\Windows"})
            self.assertEqual(len(warnings), 1)
            self.assertIn("winlibs", warnings[0])
            self.assertEqual(env["PATH"], r"C:\Windows")

    def test_env_diff(self):
        base = {"Path": r"C:\a;C:\b", "X": "1", "Y": "2", "Z": "3"}
        env = {"Path": r"C:\new;C:\a;C:\b", "X": "1", "Y": "22", "W": "4"}
        diff = runenv.env_diff(base, env)
        self.assertEqual(diff["added"], {"W": "4"})
        self.assertEqual(diff["changed"], {"Y": {"from": "2", "to": "22"}})
        self.assertEqual(diff["removed"], ["Z"])
        self.assertEqual(diff["path_prepended"], [r"C:\new"])
        same = runenv.env_diff(base, dict(base))
        self.assertEqual(same, {"added": {}, "changed": {}, "removed": [], "path_prepended": []})
        prepended_two = runenv.env_diff(
            {"PATH": r"C:\a;C:\b"}, {"PATH": r"C:\n1;C:\N2\;C:\a;C:\b"}
        )
        self.assertEqual(prepended_two["path_prepended"], [r"C:\n1", "C:\\N2\\"])
        self.assertEqual(prepended_two["added"], {})
        self.assertEqual(prepended_two["changed"], {})


class ProcsTests(unittest.TestCase):
    def test_port_free(self):
        busy = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        busy.bind(("127.0.0.1", 0))
        busy.listen(1)
        try:
            port = busy.getsockname()[1]
            self.assertFalse(procs.port_free("127.0.0.1", port))
        finally:
            busy.close()
        free = server.find_free_port(18100, 18199)
        self.assertGreaterEqual(free, 18100)
        self.assertLessEqual(free, 18199)
        self.assertTrue(procs.port_free("127.0.0.1", free))

    def test_running_programs(self):
        self.assertEqual(procs.running_programs(names=("definitely-not-running-xyz",)), [])
        found = procs.running_programs(names=(Path(sys.executable).stem,))
        self.assertIn(os.getpid(), [pid for _name, pid in found])

    def test_free_ram(self):
        self.assertGreater(procs.free_ram_mib(), 0)

    def test_preflight(self):
        self.assertEqual(procs.preflight(programs=("definitely-not-running-xyz",)), [])
        busy = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        busy.bind(("127.0.0.1", 0))
        busy.listen(1)
        try:
            port = busy.getsockname()[1]
            problems = procs.preflight(port=port, programs=("definitely-not-running-xyz",))
            self.assertEqual(len(problems), 1)
            self.assertIn(str(port), problems[0])
        finally:
            busy.close()
        with mock.patch.object(procs, "free_ram_mib", return_value=1000):
            problems = procs.preflight(
                min_free_ram_mib=1001, programs=("definitely-not-running-xyz",)
            )
            self.assertEqual(len(problems), 1)
            self.assertIn("free RAM", problems[0])
            self.assertEqual(
                procs.preflight(min_free_ram_mib=1000, programs=("definitely-not-running-xyz",)),
                [],
            )


class ClientTests(unittest.TestCase):
    def test_build_payload_defaults(self):
        payload = client.build_payload(prompt="hi", max_tokens=8)
        self.assertEqual(payload["model"], "local-model")
        self.assertEqual(payload["messages"], [{"role": "user", "content": "hi"}])
        self.assertEqual(payload["max_tokens"], 8)
        self.assertIs(payload["stream"], False)
        self.assertEqual(payload["temperature"], 0.0)
        self.assertIs(payload["logprobs"], False)
        for key in (
            "top_p", "seed", "cache_prompt", "ignore_eos", "top_logprobs",
            "chat_template_kwargs", "thinking_budget_tokens",
        ):
            self.assertNotIn(key, payload)

    def test_build_payload_keeps_falsy(self):
        payload = client.build_payload(
            prompt="hi",
            max_tokens=8,
            temperature=0,
            top_p=0.0,
            seed=0,
            cache_prompt=False,
            ignore_eos=False,
            logprobs=False,
            top_logprobs=0,
            thinking=False,
            thinking_budget=0,
        )
        self.assertEqual(payload["temperature"], 0)
        self.assertEqual(payload["top_p"], 0.0)
        self.assertEqual(payload["seed"], 0)
        self.assertIs(payload["cache_prompt"], False)
        self.assertIs(payload["ignore_eos"], False)
        self.assertIs(payload["logprobs"], False)
        self.assertEqual(payload["top_logprobs"], 0)
        self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(payload["thinking_budget_tokens"], 0)

    def test_build_payload_messages_system_extra(self):
        messages = [{"role": "user", "content": "q"}]
        payload = client.build_payload(
            messages=messages, max_tokens=4, thinking=True, extra={"top_k": 5, "stop": []}
        )
        self.assertEqual(payload["messages"], messages)
        self.assertIsNot(payload["messages"], messages)
        self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": True})
        self.assertEqual(payload["top_k"], 5)
        self.assertEqual(payload["stop"], [])

        with_system = client.build_payload(prompt="q", system="be brief", max_tokens=4)
        self.assertEqual(
            with_system["messages"],
            [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "q"},
            ],
        )
        with self.assertRaises(ValueError):
            client.build_payload(max_tokens=4)
        with self.assertRaises(ValueError):
            client.build_payload(messages=messages, prompt="q", max_tokens=4)

    def test_message_of(self):
        message = {"role": "assistant", "content": "ok", "reasoning_content": "r"}
        self.assertEqual(client.message_of({"choices": [{"message": message}]}), message)
        self.assertEqual(client.message_of({}), {})
        self.assertEqual(client.message_of({"choices": []}), {})

    def test_extract_timings_matches_bench2(self):
        scripts_dir = str(ROOT / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import bench2

        samples = [
            {
                "timings": {
                    "prompt_n": 100, "cache_n": 20, "prompt_ms": 250.0,
                    "predicted_n": 50, "predicted_ms": 1000.0, "total_ms": 0.0,
                    "draft_n": 4, "draft_n_accepted": 3,
                }
            },
            {
                "timings": {
                    "prompt_n": 0, "cache_n": 0, "prompt_ms": 0.0,
                    "predicted_n": 0, "predicted_ms": 0.0, "total_ms": 0.0,
                }
            },
            {
                "timings": {
                    "prompt_n": None, "predicted_n": "12", "prompt_ms": None,
                    "predicted_ms": "100", "total_ms": "200", "cache_n": None,
                    "draft_n": None, "draft_n_accepted": "1",
                }
            },
            {
                "timings": {
                    "prompt_n": 5, "cache_n": 7, "prompt_ms": 10.0,
                    "predicted_n": 3, "predicted_ms": 20.0, "total_ms": 30.0,
                }
            },
            {},
        ]
        for sample in samples:
            self.assertEqual(client.extract_timings(sample), bench2.extract_timings(sample))


class ServerTests(unittest.TestCase):
    def _assert_clean_stop(self, srv: server.Server) -> None:
        result = srv.stop(grace=10.0)
        self.assertTrue(result["graceful"], result)
        self.assertEqual(result["exit_code"], 0)
        self.assertGreaterEqual(result["waited_s"], 0.0)
        self.assertEqual(srv.leftover(), [])

    def test_lifecycle_and_chat(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            script = _write_fake_server(tmp)
            port = server.find_free_port(18100, 18199)
            srv = server.Server(
                [sys.executable, str(script), str(port)],
                env=dict(os.environ),
                log_path=tmp / "server.log",
                port=port,
                settle=0.0,
            )
            try:
                srv.start()
                self.assertTrue(srv.wait_ready(timeout=30, poll=0.1))
                self.assertEqual(srv.fatal_lines(), [])
                resp = client.chat(
                    "127.0.0.1",
                    port,
                    prompt="hi",
                    max_tokens=7,
                    temperature=0.0,
                    cache_prompt=False,
                    thinking=False,
                    logprobs=True,
                    top_logprobs=1,
                )
                message = client.message_of(resp)
                self.assertEqual(message["content"], "\u043f\u0440\u0438\u0432\u0435\u0442-42")
                self.assertEqual(resp["echo_max_tokens"], 7)
                self.assertEqual(resp["echo_temperature"], 0.0)
                self.assertIs(resp["echo_cache_prompt"], False)
                self.assertEqual(resp["echo_thinking"], {"enable_thinking": False})
                self.assertEqual(resp["echo_messages"], [{"role": "user", "content": "hi"}])
                timings = client.extract_timings(resp)
                self.assertEqual(timings["prompt_n"], 10)
                self.assertEqual(timings["predicted_n"], 2)
                self.assertEqual(srv.fatal_lines(), [])
                self._assert_clean_stop(srv)
            finally:
                if srv.proc is not None and srv.proc.poll() is None:
                    srv.stop(grace=5.0)

    def test_fatal_log_line_raises(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            script = _write_fake_server(tmp)
            port = server.find_free_port(18100, 18199)
            srv = server.Server(
                [sys.executable, str(script), str(port), "fatal"],
                env=dict(os.environ),
                log_path=tmp / "server.log",
                port=port,
                settle=0.0,
                load_timeout=2.0,
            )
            try:
                srv.start()
                started = time.monotonic()
                with self.assertRaises(server.ServerFatal) as ctx:
                    srv.wait_ready(timeout=20, poll=0.1)
                self.assertIn("ErrorDeviceLost", ctx.exception.line)
                self.assertLess(time.monotonic() - started, 10.0)
                self.assertEqual(len(srv.fatal_lines()), 1)
                self._assert_clean_stop(srv)
            finally:
                if srv.proc is not None and srv.proc.poll() is None:
                    srv.stop(grace=5.0)

    def test_wait_ready_false_when_process_exits(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            srv = server.Server(
                [sys.executable, "-c", "print('bye')"],
                env=dict(os.environ),
                log_path=tmp / "server.log",
                port=server.find_free_port(18100, 18199),
                settle=0.0,
            )
            try:
                srv.start()
                started = time.monotonic()
                self.assertFalse(srv.wait_ready(timeout=20, poll=0.05))
                self.assertLess(time.monotonic() - started, 10.0)
                self._assert_clean_stop(srv)
                self.assertEqual(srv.fatal_lines(), [])
            finally:
                if srv.proc is not None and srv.proc.poll() is None:
                    srv.stop(grace=5.0)

    def test_context_manager(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            script = _write_fake_server(tmp)
            port = server.find_free_port(18100, 18199)
            with server.Server(
                [sys.executable, str(script), str(port)],
                env=dict(os.environ),
                log_path=tmp / "server.log",
                port=port,
                settle=0.0,
            ) as srv:
                self.assertTrue(srv.wait_ready(timeout=30, poll=0.1))
            self.assertIsNotNone(srv.proc)
            self.assertIsNotNone(srv.proc.poll())
            self.assertEqual(srv.leftover(), [])

    def test_fatal_patterns(self):
        positives = [
            "ggml_vulkan: ErrorDeviceLost",
            "VK_ERROR_DEVICE_LOST",
            "CUDA error: device lost",
            "hipErrorNoDevice",
            "HIP error: out of memory",
            "failed to allocate 1234 bytes: out of memory",
            "ggml_assert failed",
            "Segmentation fault",
            "unhandled exception in thread",
        ]
        negatives = [
            "out of memory",
            "ggml_vulkan: using device Vulkan0",
            "draft acceptance rate = 0.5 (4 accepted / 8 generated)",
        ]
        for line in positives:
            self.assertTrue(server.fatal_line(line), line)
        for line in negatives:
            self.assertFalse(server.fatal_line(line), line)


class CompareTests(unittest.TestCase):
    @staticmethod
    def _resp(tokens: list[tuple[str, float]], content: str = "answer", reasoning: str | None = None):
        message: dict[str, object] = {"role": "assistant", "content": content}
        if reasoning is not None:
            message["reasoning_content"] = reasoning
        return {
            "choices": [
                {
                    "message": message,
                    "logprobs": {
                        "content": [{"token": tok, "logprob": lp} for tok, lp in tokens]
                    },
                }
            ]
        }

    def test_text_helpers(self):
        resp = self._resp([("a", -0.5)], content="\u041f\u0440\u0438\u0432\u0435\u0442", reasoning=None)
        self.assertEqual(compare.text_of(resp), "\u041f\u0440\u0438\u0432\u0435\u0442")
        self.assertEqual(compare.text_of({}), "")
        expected = hashlib.sha256(
            json.dumps(["\u041f\u0440\u0438\u0432\u0435\u0442", None], ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        self.assertEqual(compare.response_sha256(resp), expected)
        with_reasoning = self._resp([], content="x", reasoning="\u0434\u0443\u043c\u0430\u044e")
        expected_r = hashlib.sha256(
            json.dumps(["x", "\u0434\u0443\u043c\u0430\u044e"], ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        self.assertEqual(compare.response_sha256(with_reasoning), expected_r)

    def test_compare_equal(self):
        tokens = [("A", -0.1), ("B", -0.2)]
        a = self._resp(tokens, content="hello")
        b = self._resp(tokens, content="hello")
        result = compare.compare_responses(a, b)
        self.assertTrue(result["text_equal"])
        self.assertEqual(result["text_sha_a"], result["text_sha_b"])
        self.assertIsNone(result["first_text_diff_char"])
        lp = result["logprobs"]
        self.assertIsNotNone(lp)
        self.assertTrue(lp["equal"])
        self.assertEqual((lp["n_a"], lp["n_b"], lp["n_diff_tokens"]), (2, 2, 0))
        self.assertIsNone(lp["first_diff"])
        self.assertEqual(lp["max_abs_dlogprob"], 0.0)

    def test_compare_text_differs(self):
        a = self._resp([], content="hello world")
        b = self._resp([], content="hellp world")
        result = compare.compare_responses(a, b)
        self.assertFalse(result["text_equal"])
        self.assertNotEqual(result["text_sha_a"], result["text_sha_b"])
        self.assertEqual(result["first_text_diff_char"], 4)
        self.assertIsNone(result["logprobs"])
        self.assertEqual(compare.compare_responses(a, a)["first_text_diff_char"], None)
        short = compare.compare_responses(
            self._resp([], content="abc"), self._resp([], content="ab")
        )
        self.assertEqual(short["first_text_diff_char"], 2)

    def test_logprob_tiny_diff(self):
        a = self._resp([("a", -1.0), ("b", -2.0)], content="same")
        b = self._resp([("a", -1.0), ("b", -2.0000001)], content="same")
        result = compare.compare_responses(a, b)
        self.assertTrue(result["text_equal"])
        lp = result["logprobs"]
        self.assertFalse(lp["equal"])
        self.assertEqual(lp["n_diff_tokens"], 1)
        index, a_tok, b_tok, a_lp, b_lp = lp["first_diff"]
        self.assertEqual((index, a_tok, b_tok), (1, "b", "b"))
        self.assertEqual((a_lp, b_lp), (-2.0, -2.0000001))
        self.assertAlmostEqual(lp["max_abs_dlogprob"], 1e-7, delta=1e-12)
        self.assertNotEqual(
            compare.logprob_sha256(compare.logprob_seq(a)),
            compare.logprob_sha256(compare.logprob_seq(b)),
        )
        self.assertEqual(
            compare.logprob_sha256(compare.logprob_seq(a)),
            hashlib.sha256(
                json.dumps([("a", -1.0), ("b", -2.0)]).encode("utf-8")
            ).hexdigest(),
        )

    def test_compare_logprobs_matches_zero_draft_definitions(self):
        seq_a = [("a", -0.5), ("b", -1.0), ("c", -2.0)]
        seq_b = [("a", -0.6), ("x", -1.0), ("c", -2.0)]
        result = compare.compare_logprobs(seq_a, seq_b)
        diffs = [i for i, (x, y) in enumerate(zip(seq_a, seq_b)) if x != y]
        mx = max(
            (abs(x[1] - y[1]) for x, y in zip(seq_a, seq_b) if x[0] == y[0]),
            default=0.0,
        )
        self.assertFalse(result["equal"])
        self.assertEqual(result["n_a"], 3)
        self.assertEqual(result["n_b"], 3)
        self.assertEqual(result["n_diff_tokens"], len(diffs))
        self.assertEqual(result["n_diff_tokens"], 2)
        self.assertEqual(result["first_diff"], (0, "a", "a", -0.5, -0.6))
        self.assertEqual(result["first_diff"][0], diffs[0])
        self.assertAlmostEqual(result["max_abs_dlogprob"], mx, delta=1e-15)
        self.assertAlmostEqual(result["max_abs_dlogprob"], 0.1, delta=1e-12)
        # A length difference with an equal prefix is not equal.
        short = compare.compare_logprobs(seq_a, seq_a[:2])
        self.assertFalse(short["equal"])
        self.assertEqual((short["n_a"], short["n_b"], short["n_diff_tokens"]), (3, 2, 0))
        self.assertIsNone(short["first_diff"])
        self.assertEqual(short["max_abs_dlogprob"], 0.0)

    def test_logprob_seq_missing(self):
        self.assertEqual(compare.logprob_seq({}), [])
        self.assertEqual(compare.logprob_seq({"choices": [{"message": {"content": "x"}}]}), [])
        result = compare.compare_responses(
            {"choices": [{"message": {"content": "x"}}]},
            {"choices": [{"message": {"content": "x"}}]},
        )
        self.assertTrue(result["text_equal"])
        self.assertIsNone(result["logprobs"])


class JsonioTests(unittest.TestCase):
    def test_write_read_roundtrip_cyrillic(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "sub" / "out.json"
            obj = {
                "text": "\u041f\u0440\u0438\u0432\u0435\u0442, \u043c\u0438\u0440 \u2014 \u0451\u0436",
                "nums": [0, 1.5, None, False, True],
                "nested": {"\u043a": "\u0437\u043d\u0430\u0447"},
            }
            result = jsonio.write_json(path, obj)
            self.assertEqual(result, path)
            raw = path.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
            self.assertNotIn(b"\\u", raw)
            self.assertNotIn(b"\r\n", raw)
            self.assertTrue(raw.endswith(b"\n"))
            self.assertEqual(raw.decode("utf-8"), json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
            self.assertEqual(jsonio.read_json(path), obj)
            self.assertEqual([p.name for p in path.parent.iterdir()], ["out.json"])

    def test_read_text_any_boms(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            text = "\u0441\u0442\u0440\u043e\u043a\u0430 1\r\nline 2\n"
            utf16_le = tmp / "utf16le.log"
            utf16_le.write_bytes(b"\xff\xfe" + text.encode("utf-16-le"))
            self.assertEqual(jsonio.read_text_any(utf16_le), text)
            utf16_be = tmp / "utf16be.log"
            utf16_be.write_bytes(b"\xfe\xff" + text.encode("utf-16-be"))
            self.assertEqual(jsonio.read_text_any(utf16_be), text)
            bom8 = tmp / "bom8.json"
            obj = {"\u043a\u043b\u044e\u0447": "\u0437\u043d\u0430\u0447\u0435\u043d\u0438\u0435"}
            bom8.write_bytes(b"\xef\xbb\xbf" + json.dumps(obj, ensure_ascii=False).encode("utf-8"))
            self.assertEqual(jsonio.read_json(bom8), obj)
            plain = tmp / "plain.txt"
            plain.write_bytes(b"ok\xffdone")
            self.assertEqual(jsonio.read_text_any(plain), "ok\ufffddone")


if __name__ == "__main__":
    unittest.main()
