"""Secret-free batch worker pushed to Kaggle Tesla T4 kernels. Stdlib only."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

EMBEDDED_CONFIG = None
PERF_SOURCES = {}

# Static x86_64 Linux installer. Check the archive digest before executing it.
RUSTUP_URL = "https://static.rust-lang.org/rustup/archive/1.28.2/x86_64-unknown-linux-gnu/rustup-init"
RUSTUP_SHA256 = "20a06e644b0d9bd2fbdbfd52d42540bdde820ea7df86e92e533c073da0cdd43c"

CARGO_SUMMARY_RE = re.compile(
    r"test result:\s+(?:ok|FAILED)\.\s+(\d+)\s+passed;\s+(\d+)\s+failed;\s+(\d+)\s+ignored;"
)
TOOLCHAIN_CHANNEL_RE = re.compile(r'^\s*channel\s*=\s*"([^"]+)"', re.MULTILINE)
SECRET_PATTERNS = (
    re.compile(r"\bKGAT_[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{12,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{12,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{8,}\b"),
)

MAX_LOG_BYTES = 1024 * 1024
OUT_ROOT = Path("/kaggle/working/out")


def _redact(text: str) -> str:
    cleaned = text
    for pattern in SECRET_PATTERNS:
        cleaned = pattern.sub("[REDACTED]", cleaned)
    return cleaned


def _cap_log(text: str) -> str:
    redacted = _redact(text)
    encoded = redacted.encode("utf-8", errors="replace")
    if len(encoded) <= MAX_LOG_BYTES:
        return redacted
    tail = encoded[-MAX_LOG_BYTES:].decode("utf-8", errors="ignore")
    return "[truncated]\n" + tail


def parse_cargo_test_counts(output: str) -> dict[str, int]:
    matches = CARGO_SUMMARY_RE.findall(output)
    if not matches:
        raise ValueError("no cargo test summary found in output")
    return {
        "passed": sum(int(m[0]) for m in matches),
        "failed": sum(int(m[1]) for m in matches),
        "ignored": sum(int(m[2]) for m in matches),
    }


def parse_gpu_inventory(csv_text: str) -> list[dict]:
    gpus = []
    for line in csv_text.splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            raise ValueError(f"unexpected nvidia-smi line: {line!r}")
        uuid, name, cc, driver, mem = parts[:5]
        if "Tesla T4" not in name:
            raise ValueError(f"expected Tesla T4, found {name!r}")
        major, minor = (int(x) for x in cc.split(".", 1))
        if (major, minor) != (7, 5):
            raise ValueError(f"expected compute capability 7.5, found {cc!r}")
        gpus.append(
            {
                "uuid": uuid,
                "name": name,
                "compute_capability": [major, minor],
                "driver_version": driver,
                "memory_mib": int(float(mem)),
            }
        )
    if not gpus:
        raise ValueError("no Tesla T4 GPUs detected")
    return gpus


def read_rust_channel(repo_dir: Path) -> str:
    text = (repo_dir / "rust-toolchain.toml").read_text(encoding="utf-8")
    match = TOOLCHAIN_CHANNEL_RE.search(text)
    if not match:
        raise ValueError("unable to read channel from rust-toolchain.toml")
    return match.group(1)


def write_outputs_with_checksums(
    out_dir: Path,
    manifest: dict,
    results: dict,
    logs: dict[str, str] | None = None,
) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, bytes] = {
        "manifest.json": (
            json.dumps(manifest, indent=2, allow_nan=False) + "\n"
        ).encode("utf-8"),
        "results.json": (json.dumps(results, indent=2, allow_nan=False) + "\n").encode(
            "utf-8"
        ),
    }
    if logs:
        for rel, content in sorted(logs.items()):
            processed = _cap_log(content) if rel.endswith(".log") else _redact(content)
            files[rel] = processed.encode("utf-8")

    sums = []
    for rel, data in sorted(files.items()):
        dest = out_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        sums.append(f"{hashlib.sha256(data).hexdigest()}  {rel}")
    (out_dir / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")


def _run(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    deadline: float,
    check: bool = True,
) -> tuple[int, str]:
    remaining = max(1.0, deadline - time.monotonic())
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=remaining,
        check=False,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"command failed ({proc.returncode}): {' '.join(cmd)}\n{_cap_log(proc.stdout)}"
        )
    return proc.returncode, proc.stdout


def _fetch_repo(repo_url: str, sha: str, dest: Path, deadline: float) -> None:
    if not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", sha):
        raise ValueError("expected a full lowercase Git ID")
    fmt = "sha256" if len(sha) == 64 else "sha1"
    dest.mkdir(parents=True, exist_ok=True)
    _run(["git", "init", "-q", f"--object-format={fmt}"], cwd=dest, deadline=deadline)
    _run(["git", "remote", "add", "origin", repo_url], cwd=dest, deadline=deadline)
    _run(["git", "fetch", "--depth", "1", "origin", sha], cwd=dest, deadline=deadline)
    _run(
        ["git", "checkout", "-q", "--detach", "FETCH_HEAD"], cwd=dest, deadline=deadline
    )
    _, head = _run(["git", "rev-parse", "HEAD"], cwd=dest, deadline=deadline)
    if head.strip() != sha:
        raise RuntimeError("checkout does not match requested commit")


def _ensure_rust(channel: str, env: dict[str, str], deadline: float) -> str:
    cargo_bin = Path.home() / ".cargo" / "bin"
    env["PATH"] = f"{cargo_bin}:{env.get('PATH', '')}"
    if shutil.which("rustup", path=env["PATH"]) is None:
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "rustup-init"
            with urllib.request.urlopen(RUSTUP_URL, timeout=60) as response:
                data = response.read(32 * 1024 * 1024)
            if hashlib.sha256(data).hexdigest() != RUSTUP_SHA256:
                raise RuntimeError("rustup-init checksum mismatch")
            exe.write_bytes(data)
            exe.chmod(0o700)
            _run(
                [str(exe), "-y", "--no-modify-path", "--default-toolchain", "none"],
                env=env,
                deadline=deadline,
            )
    _run(
        [
            "rustup",
            "toolchain",
            "install",
            channel,
            "--no-self-update",
            "--profile",
            "minimal",
            "--component",
            "clippy",
            "--component",
            "rustfmt",
        ],
        env=env,
        deadline=deadline,
    )
    _, rustc_ver = _run(["rustc", f"+{channel}", "-V"], env=env, deadline=deadline)
    return rustc_ver.strip()


def _setup_venv(
    repo_dir: Path, work_dir: Path, env: dict[str, str], deadline: float
) -> Path:
    venv_dir = work_dir / "venv"
    _run([sys.executable, "-m", "venv", str(venv_dir)], env=env, deadline=deadline)
    py = venv_dir / "bin" / "python"
    _run(
        [
            str(py),
            "-m",
            "pip",
            "install",
            "--quiet",
            "-r",
            str(repo_dir / "tools/reference/requirements.txt"),
        ],
        env=env,
        deadline=deadline,
    )
    env["PATH"] = f"{venv_dir / 'bin'}:{env['PATH']}"
    return py


def _provision_models(
    py: Path,
    repo_dir: Path,
    models_dir: Path,
    models: list[str],
    env: dict[str, str],
    deadline: float,
) -> None:
    if not models:
        return
    models_dir.mkdir(parents=True, exist_ok=True)
    code = (
        "import sys; from pathlib import Path; "
        "sys.path.insert(0, str(Path('tools/reference').resolve())); "
        "from model_snapshot import validate; "
        "models = Path(sys.argv[1]); "
        "[validate(models, size, download=True) for size in sys.argv[2:]]"
    )
    _run(
        [str(py), "-c", code, str(models_dir), *models],
        cwd=repo_dir,
        env=env,
        deadline=deadline,
    )


def _cuda12_env(
    repo_dir: Path, py: Path, base_env: dict[str, str], deadline: float
) -> dict[str, str]:
    _, nvidia_dir = _run(
        [
            str(py),
            "-c",
            "import sysconfig; print(sysconfig.get_path('purelib') + '/nvidia')",
        ],
        env=base_env,
        deadline=deadline,
    )
    nvidia = Path(nvidia_dir.strip())
    links = repo_dir.parent / "cuda12-links"
    links.mkdir(parents=True, exist_ok=True)
    for src, name in [
        (nvidia / "cuda_nvrtc/lib/libnvrtc.so.12", "libnvrtc.so"),
        (nvidia / "cublas/lib/libcublas.so.12", "libcublas.so"),
    ]:
        if not src.is_file():
            raise RuntimeError(f"missing pinned CUDA 12.8 library: {src}")
        target = links / name
        if target.exists() or target.is_symlink():
            target.unlink()
        target.symlink_to(src)
    nccl = nvidia / "nccl/lib/libnccl.so.2"
    if nccl.is_file():
        target = links / "libnccl.so"
        if target.exists() or target.is_symlink():
            target.unlink()
        target.symlink_to(nccl)
    env = dict(base_env)
    env["CUDA_INCLUDE_DIR"] = str(nvidia / "cuda_runtime/include")
    ld = env.get("LD_LIBRARY_PATH", "")
    parts = [
        str(links),
        str(nvidia / "cuda_nvrtc/lib"),
        str(nvidia / "cublas/lib"),
        str(nvidia / "cuda_runtime/lib"),
    ]
    if ld:
        parts.append(ld)
    env["LD_LIBRARY_PATH"] = ":".join(parts)
    return env


def _probe_cuda_versions(
    py: Path, env: dict[str, str], deadline: float
) -> tuple[list[int], int]:
    code = (
        "import importlib.metadata as m, json; "
        "nv = m.version('nvidia-cuda-nvrtc-cu12').split('.'); "
        "cb = m.version('nvidia-cublas-cu12').split('.'); "
        "print(json.dumps({'nvrtc': [int(nv[0]), int(nv[1])], 'cublas_major': int(cb[0]) * 100 + int(cb[1])}))"
    )
    _, out = _run([str(py), "-c", code], env=env, deadline=deadline)
    info = json.loads(out.strip())
    return info["nvrtc"], info["cublas_major"]


def _prepare_perf(src: Path, benchmark: str) -> None:
    """Use the same integration test in both disposable checkouts.

    A read-only accessor lets the test snapshot one completed trial without
    changing the engine's rolling 1024-observation distributions.
    """
    with (src / "tests/paired_latency.rs").open("x", encoding="utf-8") as test:
        test.write(benchmark)
    with (src / "src/engine.rs").open("a", encoding="utf-8") as engine:
        engine.write("""
impl Timings {
    pub fn recent_ns(&self, n: usize) -> Vec<u128> {
        assert!(n <= self.0.len());
        self.0.iter().skip(self.0.len() - n).map(Duration::as_nanos).collect()
    }
}
""")


def _execute_profile(
    cfg: dict,
    repo_dir: Path,
    work_dir: Path,
    py: Path,
    cuda_env: dict[str, str],
    deadline: float,
) -> tuple[list[dict], dict[str, str], str, dict | None]:
    profile = cfg["profile"]
    models_dir = work_dir / "models"
    env = dict(cuda_env)
    env["VULK_MODELS"] = str(models_dir)
    env["VULK_REFERENCE"] = str(work_dir / "reference")
    if profile != "perf":
        env["CUDA_VISIBLE_DEVICES"] = "0,1" if profile == "dual" else "0"
    checks: list[dict] = []
    logs: dict[str, str] = {}
    telemetry: dict | None = None
    overall = "PASS"

    def record_cargo(name: str, cmd: list[str], cwd: Path = repo_dir) -> None:
        nonlocal overall
        t0 = time.monotonic()
        rc, out = _run(cmd, cwd=cwd, env=env, deadline=deadline, check=False)
        dt = time.monotonic() - t0
        logs[f"logs/{name}.log"] = out
        counts = {"passed": 0, "failed": 0, "ignored": 0}
        try:
            counts = parse_cargo_test_counts(out)
        except ValueError:
            pass
        status = (
            "PASS"
            if rc == 0 and counts["passed"] > 0 and counts["failed"] == 0
            else "FAIL"
        )
        if status != "PASS":
            overall = "FAIL"
        checks.append(
            {
                "name": name,
                "kind": "cargo_test",
                "status": status,
                "duration_seconds": dt,
                **counts,
            }
        )

    def record_script(
        name: str, cmd: list[str], extra_env: dict[str, str] | None = None
    ) -> None:
        nonlocal overall
        t0 = time.monotonic()
        run_env = dict(env)
        if extra_env:
            run_env.update(extra_env)
        rc, out = _run(cmd, cwd=repo_dir, env=run_env, deadline=deadline, check=False)
        dt = time.monotonic() - t0
        logs[f"logs/{name}.log"] = out
        status = "PASS" if rc == 0 else "FAIL"
        if status != "PASS":
            overall = "FAIL"
        checks.append(
            {"name": name, "kind": "script", "status": status, "duration_seconds": dt}
        )

    if profile == "smoke":
        record_cargo(
            "synthetic_prefill_and_failed_load",
            [
                "cargo",
                "test",
                "--locked",
                "--release",
                "--all-features",
                "--test",
                "checkpoint",
                "--",
                "--ignored",
                "--exact",
                "synthetic_prefill_and_failed_load",
                "--nocapture",
            ],
        )
        record_cargo(
            "cuda_compiler_tests",
            [
                "cargo",
                "test",
                "--locked",
                "--release",
                "--features",
                "cuda",
                "--lib",
                "cuda::compiler::tests::compile_",
                "--",
                "--ignored",
                "--test-threads=1",
                "--nocapture",
            ],
        )
    elif profile == "correctness":
        record_script("check_t4", ["bash", "tools/reference/check-t4.sh"])
    elif profile == "dual":
        record_script("check_dual", ["bash", "tools/reference/check-dual.sh"])
    elif profile == "quant-kv":
        record_script("check_quantized", ["bash", "tools/reference/check-quantized.sh"])
        record_script("check_kv", ["bash", "tools/reference/check-kv.sh"])
    elif profile == "sanitize":
        record_script(
            "check_t4_sanitize",
            ["bash", "tools/reference/check-t4.sh"],
            {"VULK_SANITIZE": "1"},
        )
    elif profile == "perf":
        base_dir = work_dir / "base"
        repo_url = f"https://github.com/{cfg['repository']}.git"
        _fetch_repo(repo_url, cfg["baseline_sha"], base_dir, deadline)

        for name, source in PERF_SOURCES.items():
            if name.endswith(".py"):
                (work_dir / name).write_text(source, encoding="utf-8")

        def build_exec_bin(src_dir: Path) -> Path:
            _prepare_perf(src_dir, PERF_SOURCES["paired_latency.rs"])
            _, out = _run(
                [
                    "cargo",
                    "test",
                    "--locked",
                    "--release",
                    "--all-features",
                    "--test",
                    "paired_latency",
                    "--no-run",
                    "--message-format=json",
                ],
                cwd=src_dir,
                env=env,
                deadline=deadline,
            )
            for line in out.splitlines():
                if not line.startswith("{"):
                    continue
                msg = json.loads(line)
                if (
                    msg.get("reason") == "compiler-artifact"
                    and msg.get("target", {}).get("name") == "paired_latency"
                ):
                    exe = msg.get("executable")
                    if exe:
                        return Path(exe)
            raise RuntimeError(f"execution test binary not found for {src_dir}")

        base_bin = build_exec_bin(base_dir)
        cand_bin = build_exec_bin(repo_dir)
        paired_out = work_dir / "paired"
        cmd = [
            str(py),
            str(work_dir / "paired.py"),
            str(base_bin),
            str(cand_bin),
            str(paired_out),
            "--timed-trials",
            "--pairs",
            str(cfg["pairs"]),
            "--baseline-label",
            "baseline",
            "--candidate-label",
            "candidate",
            "--seed",
            str(cfg["seed"]),
            "--cooldown-seconds",
            str(cfg["cooldown_seconds"]),
        ]
        if cfg.get("allow_identical"):
            cmd.append("--allow-identical")
        t0 = time.monotonic()
        rc, out = _run(cmd, cwd=repo_dir, env=env, deadline=deadline, check=False)
        dt = time.monotonic() - t0
        logs["logs/paired_default_latency.log"] = out
        # Copy only the fixed artifact names. Retain partial diagnostics on failure.
        for phase in ("baseline", "candidate"):
            for i in range(1, cfg["pairs"] + 1):
                for suffix in ("log", "gpu.csv"):
                    f = paired_out / f"{i}-{phase}.{suffix}"
                    if f.is_file():
                        logs[f"logs/paired/{f.name}"] = f.read_text(encoding="utf-8")
        for filename, rel in (
            ("report.json", "logs/paired-report.json"),
            ("manifest.json", "logs/paired-manifest.json"),
            ("default.csv", "default.csv"),
        ):
            if (paired_out / filename).is_file():
                logs[rel] = (paired_out / filename).read_text(encoding="utf-8")
        report = json.loads(logs.get("logs/paired-report.json", "{}"))
        overall = report.get("verdict", "FAIL")
        telemetry = report.get("telemetry")
        if {"PASS": 0, "INCONCLUSIVE": 2, "INVALID": 1, "FAIL": 1}.get(overall) != rc:
            overall = "FAIL"
        checks.append(
            {
                "name": "paired_default_latency",
                "kind": "benchmark",
                "status": overall,
                "duration_seconds": dt,
            }
        )

    return checks, logs, overall, telemetry


def run_worker(cfg: dict) -> int:
    started = time.monotonic()
    deadline = started + float(cfg["internal_timeout"])
    logs: dict[str, str] = {}
    manifest = {
        "schema_version": 1,
        "profile": cfg["profile"],
        "candidate_sha": cfg["candidate_sha"],
        "baseline_sha": cfg.get("baseline_sha"),
        "gpu_name": "unknown",
        "gpu_count": 0,
        "compute_capability": [0, 0],
        "nvrtc": [0, 0],
        "cublas_major": None,
        "driver_version": "unknown",
        "rustc_version": "unknown",
    }
    results = {
        "schema_version": 1,
        "profile": cfg["profile"],
        "status": "FAIL",
        "duration_seconds": 0.0,
        "checks": [],
    }
    try:
        _, gpu_csv = _run(
            [
                "nvidia-smi",
                "--query-gpu=uuid,name,compute_cap,driver_version,memory.total",
                "--format=csv,noheader,nounits",
            ],
            deadline=deadline,
        )
        gpus = parse_gpu_inventory(gpu_csv)
        if len(gpus) < cfg["min_gpus"]:
            raise RuntimeError(
                f"profile {cfg['profile']} requires {cfg['min_gpus']} T4 GPU(s), found {len(gpus)}"
            )
        manifest.update(
            gpu_name=gpus[0]["name"],
            gpu_uuid=gpus[0]["uuid"],
            gpu_count=len(gpus),
            compute_capability=gpus[0]["compute_capability"],
            driver_version=gpus[0]["driver_version"],
        )
        logs["hardware.csv"] = gpu_csv

        free_gib = shutil.disk_usage("/tmp").free / (1024**3)
        if free_gib < cfg["min_disk_gib"]:
            raise RuntimeError(
                f"insufficient /tmp disk space: {free_gib:.1f} GiB < {cfg['min_disk_gib']} GiB"
            )

        with tempfile.TemporaryDirectory(prefix="vulk-ci-") as tmp:
            work_dir = Path(tmp)
            repo_dir = work_dir / "repo"
            repo_url = f"https://github.com/{cfg['repository']}.git"
            _fetch_repo(repo_url, cfg["candidate_sha"], repo_dir, deadline)

            env = dict(os.environ)
            channel = read_rust_channel(repo_dir)
            manifest["rustc_version"] = _ensure_rust(channel, env, deadline)
            py = _setup_venv(repo_dir, work_dir, env, deadline)
            nvrtc, cublas_major = _probe_cuda_versions(py, env, deadline)
            manifest["nvrtc"] = nvrtc
            manifest["cublas_major"] = cublas_major
            cuda_env = _cuda12_env(repo_dir, py, env, deadline)
            # CUDA and nvidia-smi can enumerate multi-GPU hosts differently.
            cuda_env["CUDA_VISIBLE_DEVICES"] = gpus[0]["uuid"]
            _provision_models(
                py, repo_dir, work_dir / "models", cfg["models"], cuda_env, deadline
            )

            checks, profile_logs, overall, telemetry = _execute_profile(
                cfg, repo_dir, work_dir, py, cuda_env, deadline
            )
            logs.update(profile_logs)
            results["checks"] = checks
            results["status"] = overall
            if telemetry is not None:
                results["telemetry"] = telemetry
    except (
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
        TypeError,
        subprocess.SubprocessError,
    ) as exc:
        logs["logs/worker-error.log"] = repr(exc) + "\n"
        results["status"] = "FAIL"
        if not results["checks"]:
            results["checks"] = [
                {
                    "name": cfg["required_checks"][0]
                    if cfg["required_checks"]
                    else "worker",
                    "kind": "worker",
                    "status": "FAIL",
                    "duration_seconds": time.monotonic() - started,
                }
            ]
    finally:
        results["duration_seconds"] = time.monotonic() - started
        write_outputs_with_checksums(OUT_ROOT, manifest, results, logs)

    return (
        0
        if results["status"] == "PASS"
        else 2
        if results["status"] == "INCONCLUSIVE"
        else 1
    )


if __name__ == "__main__":
    if EMBEDDED_CONFIG is None:
        raise SystemExit(
            "EMBEDDED_CONFIG not set; render this script via kaggle_dispatch.py"
        )
    # Kaggle must finish saving artifacts even for a failed or inconclusive
    # check. The secret-free verifier translates results.json to the CI exit code.
    run_worker(EMBEDDED_CONFIG)
