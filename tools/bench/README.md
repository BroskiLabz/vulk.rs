# Reproduce the single-T4 comparison

See the [results and limitations](../../docs/benchmarks/llama-cpp.md). To
recalculate the CSVs from the recorded measurements, run this from the
repository root with Python 3.11 or later. No GPU or Python packages are needed.

```sh
python3 tools/bench/summarize.py docs/benchmarks/t4
```

## Run on hardware

Use a dedicated Linux x86-64 NVIDIA T4 with a CUDA 12.8 compatible driver,
four CPU cores, an unused loopback port 18942, Rust via rustup, g++, uv,
git, curl and space for both sets of weights. Run the blocks in one Bash
shell from the repository root. Keep the GPU idle until setup completes.
The server and scorer use the Phase 9.1 commit. The harness comes from
this checkout.

```bash
set -euo pipefail
D=$(mktemp -d)
echo "$D"
mkdir "$D/run" "$D/bin" "$D/ref"
git archive ddd407f46c8170692084ba1bcc8df84c3496d7708b64d25b9680c1c790842f9c | tar -xf - -C "$D/run"
cp tools/bench/{compare.py,telemetry.py,score.cpp,summarize.py} "$D/"
cd "$D"
unset VULK_API_KEY UV_SYSTEM_PYTHON
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 HF_HUB_DISABLE_XET=1
export VULK_MODELS="$D/models" VULK_REFERENCE="$D/ref"
uv venv --python 3.11 venv
source venv/bin/activate
uv pip install --index-strategy unsafe-best-match -r run/tools/reference/requirements.txt \
  psutil==7.2.2 nvidia-ml-py==13.620.70 pyarrow==23.0.1 gguf==0.19.0 \
  sentencepiece==0.2.3 protobuf==4.25.9
source run/tools/reference/cuda12.sh
export PYTHONPATH="$D/run/tools/reference:$D/llama/gguf-py"
(cd run && cargo build --locked --release --all-features --bin vulk-server)

base=https://github.com/ggml-org/llama.cpp
git clone --depth 1 --branch b13701 "$base.git" llama
test "$(git -C llama rev-parse HEAD)" = 8d72c26b8e9099e8e009ca94dad708e149171c0a
curl -fsSL "$base/releases/download/b13701/llama-b13701-bin-ubuntu-cuda-12.8-x64.tar.gz" -o binary.tgz
echo 'd97c1641d201999357c1c5d316c02b1bdd193f84b21af7bd9943c45269f4b147  binary.tgz' | sha256sum -c -
tar -xzf binary.tgz --strip-components=1 -C bin
```

SHA-256 fingerprints recorded on the test host are below. Local builds of
the Rust server can differ with build paths and linker versions.

```text
293a9a2ed427f4c0be12a4bf9d34bcd7c03a9a641a1e330d7057ce827fdf08ce  run/target/release/vulk-server
9848b61bdd3865b1f6c2f39f972566d9c6d02af0af8b401c70136838e03a63f6  bin/llama-server
71db6481e5c90d06f9fb2a58be14c7d5b672f44d3e494770013f0eaa486c053b  bin/libllama.so
```

### Checkpoints and inputs

The [validator](../reference/quality.py) fetches pinned Hugging Face revisions
and checks each file against [SHA256SUMS](../reference/SHA256SUMS). Convert
those same files to F16 GGUF. The ARC checksums are in `compare.py`.

```bash
python - <<'PY'
from pathlib import Path
from quality import validate
for size in ("0.5B", "3B"):
    validate(Path("models"), size, True)
PY
for size in 0.5B 3B; do
  python llama/convert_hf_to_gguf.py "models/$size" --outtype f16 --outfile "$size.gguf"
done
sha256sum -c <<'SUMS'
8f60a482cd849947171b4233e9713de650e65b4819cf1da2e4a03e364d4cd7e5  0.5B.gguf
3a6dd20ffb262948cfe7347836fee0055fd1f8363a93c5d9165252d82e9c20be  3B.gguf
SUMS
for t in Easy Challenge; do
  curl -fsSL "https://huggingface.co/datasets/allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/ARC-$t/test-00000-of-00001.parquet" -o "$t.parquet"
done
python run/tools/reference/corpus.py --output "$D/ref/corpus"
python run/tools/reference/runtime_quality.py "$D/models" "$D/ref/corpus" "$D/ref" --model 0.5B --model 3B
(cd ref && head -2 ../run/tools/reference/score.sha256 | sha256sum -c -)
```

### Teacher-forced scoring

The existing Rust test reports per-split losses. The C++ helper writes the
number of next-token labels and total negative log likelihood per document
in the same split order. Both clear KV between documents.

```bash
python - >ids <<'PY'
import json
docs = json.load(open("ref/score-0.5B.json"))
assert docs == json.load(open("ref/score-3B.json"))
for split in ("dev", "heldout", "long", "original"):
    for doc in docs[split]:
        print(*doc)
PY
g++ -O3 -std=c++17 -Wall -Wextra -fopenmp -I llama/include -I llama/ggml/include \
  score.cpp -Lbin -Wl,-rpath-link,bin -l:libllama.so -lggml -o bin/score
for size in 0.5B 3B; do
  (cd run && VULK_LONG_MODEL="$size" VULK_KV_PRECISION=fp16 VULK_WEIGHT_PRECISION=fp16 \
    cargo test --release --locked --all-features --lib phase9_runtime_quality -- \
      --ignored --nocapture --test-threads=1) | grep 'runtime {' >>rustscore.log
  LD_LIBRARY_PATH="$D/bin:$LD_LIBRARY_PATH" OMP_NUM_THREADS=4 \
    bin/score "$size.gguf" <ids >"llama-$size.nll"
done
```

### Paired HTTP runs

Use fresh directories for each experiment. compare.py stops on an existing
record. Use recovery.py for verified resume. Server logs stay alongside
each file. Leave assertions enabled.

```bash
for mode in quality speed prose; do
  python compare.py "$mode" "fair-$mode"
done
```

The separate batch-size check repeats the first pair with 256-token bounds.
This uses the same three bursts per case. It only changes the launch flags
and number of pairs.

```bash
python - <<'PY'
from argparse import Namespace
from pathlib import Path
import compare

default = compare.command
def bounded(engine, size, group):
    limits = ["--prefill-chunk", "256", "--max-batch-tokens", "256"] if engine == "vulk" else ["-b", "256", "-ub", "256"]
    return default(engine, size, group) + limits

compare.command = bounded
compare.PAIRS = 1
compare.run(Namespace(mode="speed", output=Path("fair-budget"), models=compare.SIZES))
PY
for mode in quality speed prose budget; do
  python - "fair-$mode" >"$mode.jsonl" <<'PY'
import json, pathlib, sys
for path in sorted(pathlib.Path(sys.argv[1]).glob("*.json")):
    print(json.dumps(json.loads(path.read_text()), separators=(",", ":"), allow_nan=False))
PY
done
python summarize.py .
```

The raw JSONL files contain commands, samplers, measurements and response
hashes or answer letters. Each sample is elapsed seconds, device memory
bytes, server RSS bytes, SM clock MHz, temperature °C and GPU utilization
percent, in that order. Each timed burst contains its wall time and the
client records in prompt order. See `pairs.csv` for the individual trials
and `summary.csv` for the medians. `budget.csv` covers the separate check.
`quality.csv` and `perplexity.csv` come from the untimed evaluations.

## Long-context diagnosis

See [the profile and decision](../../docs/benchmarks/long-context.md).
Rebuild the summary locally from the recorded trials with
`python3 tools/bench/context_summary.py docs/benchmarks/long-context`.

To repeat the service sweep, use the same setup and inputs through
“Checkpoints and inputs”. Also copy `context.py` and `attention_probe.py`
to the scratch directory next to `compare.py`. Run one server at a time
on an idle device 0. Each mode opens fresh per-model JSONL files exclusively.

```bash
python context.py events
python context.py flash
python context.py direct --groups single
python context.py no_flash --groups single
python context.py normal
python context.py larger --groups single
```

* `normal` uses the original Vulk server. `events` adds detailed profiling.
  `direct` adds detailed profiling and disables only graph replay, retaining
  optimized kernels. It requests one and 32 outputs from the same prompt.
  `larger` sets the prompt chunk size to 256, keeping the 256-position budget.
* `flash` and `no_flash` use llama.cpp with `-fa on` and `-fa off`.
  The shorter control runs cover only the 128- and 2,048-token inputs.
* `split` is a label for a scratch-build experiment. In a separate copy
  of the Phase 9.1 tree, the only change was to the assignment to
  `p.split` in `src/cuda/packed.rs`. The expression for this FP16-only
  experiment was `b.split_attention() || (n >= 64 && b.rows.as_chunks::<2>().0.iter().any(|r| r[1] >= 256))`.
  The same eight-warp implementation is already used by the decode path.
  This predicate applies to a whole batch, including short rows mixed into
  a long prefill. Do not use this diagnostic build for other cache formats.
  Run `normal` in the isolated directory with that release binary under
  `run/target/release` and symlinks to the same models, inputs and reference
  files. Run the Rust scoring step there too, with the original environment.

For the separate `repeat.jsonl` check, use `compare.py`'s original
`single` cases, Qwen 3B, pair IDs 0 and 1. Call `measure` with three
rounds per case. Start a new server per build per pair. Pair 0 runs
the isolated binary first, then the original, each in case order 0, 1.
Pair 1 reverses both orders. Each row records the command, input hash,
NVML samples and client timings. The tested server SHA-256 hashes were
`55fe18313e7798eb436b58e056e2522a1fb75f70c6f73d24567de8d8e13defb9`
for the original and `28f47df29d17922fcd19c4abbd3977f968567b7e7336617acb6ae815da5645f7`
for the isolated build.

To combine the service measurements, use the following layout with only
these trials in the scratch directory. `isolated` holds the second build
and its four `normal` runs.

```bash
python - <<'PY' >context.jsonl
import json
from pathlib import Path
for root in (Path("."), Path("isolated")):
    for path in sorted(root.glob("*-?*B-*.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if root.name == "isolated":
                assert row["mode"] == "normal"
                row["mode"] = "split"
            print(json.dumps(row, separators=(",", ":"), allow_nan=False))
PY
```

Run `python attention_probe.py >probe.csv` separately. It uses the reference
PyTorch environment, NVRTC 12.8 and one visible T4. We used the idle second
T4 for the isolated probe and the additional Rust scoring test. The probe
compiles the existing `phase0.cu` by itself, checks against a dense FP32
reference and times CUDA graph replays. It does not invoke an HTTP server.

## Phase 9.2

The [Phase 9.2 report](../../docs/phase-9.2.md) uses the same checkpoints,
token splits, llama.cpp release, loopback client and sampling parameters.
Recompute its tables with Python 3.11 or later from the repository root.

```sh
python3 tools/bench/summarize.py docs/phase-9.2
python3 tools/bench/regression.py docs/phase-9.2
```

### Fresh measurements

Use the hardware preparation above in a fresh directory. Keep the Phase
9.1 server in `base/target/release/vulk-server`. Build the current checkout
in a separate directory with the same release flags. Copy its binary to
`run/target/release/vulk-server` under the benchmark directory. Keep both
copies independent of Cargo's build directories until every pair finishes.
Run the same scoring and paired HTTP commands above. Use the current
`tools/bench` directory for the scripts. Keep CUDA device 0 idle between
jobs and do not run two servers on the same port.

For the old control, create a separate directory with `run` pointing to
`base`, plus links to the same `models`, `ref` and ARC files. Run
`context.py normal` and `context.py mixed` there. For the single-pair
control use `compare.run` as in the batch-limit example with
`compare.PAIRS = 1` and `compare.ENGINES = ("vulk",)`, and leave the launch
flags unchanged. Collect speed and prose in `before.jsonl`, task answers
in `previousanswers.jsonl` and the two context modes in `before-ctx.jsonl`.
The recorded single-pair control predates per-event gap logging. Its
mixed run includes gaps.

Run `context.py normal`, `context.py mixed` and
`context.py events --groups single` in the candidate directory. Concatenate
their JSONL records into `after-ctx.jsonl`. Each mixed burst contains
seven 128-token prompts and one 768-token prompt. The reducer checks
prompt and completion hashes, counts, graph replays and step budgets.

For the extra alternating short-prompt test, put the frozen servers in
`base` and `final/run`, with each binary under `target/release`. Run in
the directory with the benchmark inputs and `compare.py`.

```bash
python - <<'PY'
from pathlib import Path
from argparse import Namespace
import compare as c
c.CASES={"multi":c.CASES["multi"][:2]}
c.ENGINES=("9.1","9.2")
command,measure = c.command,c.measure
def choose(engine,*args):
    folder="base" if engine=="9.1" else "final/run"
    return [folder + "/target/release/vulk-server", *command("vulk",*args)[1:]]
c.command=choose
c.measure=lambda pool,device,proc,engine,*args: measure(pool,device,proc,"vulk",*args)
c.PAIRS=4
c.run(Namespace(mode="speed",output=Path("short"),models=c.SIZES))
PY
python - >short.jsonl <<'PY'
import json
from pathlib import Path
for f in sorted(Path("short").glob("*.json")):
    print(json.dumps(json.loads(f.read_text()), separators=(",", ":"), allow_nan=False))
PY
```

The separate follow-up in [tails.py](tails.py) measures one short
0.5B client and mixed and prose bursts on 3B. Place the current server
under `final/run/target/release`, keep the old one under `base`, set
`CUDA_VISIBLE_DEVICES=0` and run `python tails.py` in the scratch directory.
This writes `tails.jsonl` for two additional alternating pairs. Only the
control and candidate binaries for the comparison should be on GPU 0.

### Rust comparisons

From the current Rust checkout with the reference environment active,
run the following after generating the frozen score splits above.
The quality test loads two copies of each model, scores the same labels
on shuffled pages and checks both chunk sizes against the original path
at the same chunk size.
Use only the prefill test for the scoring log. Take its eight
`runtime` records immediately following the two
`attention chunk 128` headers for `rustscore.log`. Keep the 256-token
results separate. The long-window test needs the Transformers fixtures
from `tools/reference/long_context.py`.

```bash
tests=(cargo test --locked --release --all-features)
flags=(--ignored --nocapture --test-threads=1)
"${tests[@]}" --lib long_attention_matches -- "${flags[@]}"
"${tests[@]}" --test long_context phase9_long_graph_transitions -- "${flags[@]}"
for size in 0.5B 3B; do
    export VULK_LONG_MODEL="$size"
    "${tests[@]}" --lib phase9_long_attention_quality -- "${flags[@]}"
    "${tests[@]}" --lib phase9_long_decode_quality -- "${flags[@]}"
    "${tests[@]}" --lib phase9_long_context -- "${flags[@]}"
    VULK_LONG_CONTEXT=8192,16384 "${tests[@]}" --test long_context phase9_long_latency -- "${flags[@]}"
    VULK_LONG_CONTEXT=512,1024,4096 VULK_LONG_SECONDS=0 "${tests[@]}" --test long_context phase9_long_soak -- "${flags[@]}"
done
```

When `run/kernels/prefill.cu` is present, `attention_probe.py` compiles it
alongside `phase0.cu`. It compares shared-page prefill with the original
single-warp kernel and partitioned decode with the original eight-warp
kernel, requiring identical results. Decode timings include the merge.

## Phase 9.2.1

Build the previously released `219a0ef` in `base` and the candidate in
`run` with the same locked release command and all features. Use the
T4 environment, checked models, FP16 GGUFs and ARC files described above.
The prompt, output and server flags must match the Phase 9.2 runs.
Run the following from the private directory containing both builds.

```bash
python run/tools/reference/runtime_quality.py models ref/corpus ref --model 0.5B --model 3B --extended
python run/tools/bench/attention_probe.py --sweep >shuffled.csv
python run/tools/bench/attention_probe.py --sweep --contiguous >contiguous.csv
(
  cd run
  for size in 0.5B 3B; do
    export VULK_LONG_MODEL="$size"
    for check in phase9_long_attention_quality phase9_long_decode_quality phase9_extended_decode_windows; do
      cargo test --locked --release --all-features --lib "$check" -- --ignored --test-threads=1 --nocapture
    done
  done
)
# Prepare builds.json as described below. Reserve an idle GPU and stop other jobs.
sha256sum base/target/release/vulk-server run/target/release/vulk-server bin/llama-server > servers.sha256
python run/tools/bench/recovery.py run results --models 3B 0.5B
sha256sum -c servers.sha256
python run/tools/bench/recovery.py reduce results
```

The runner rotates three fresh servers in two blocks of four comparisons.
It reverses each order in the second block and repeats its prompts. A
completed invocation is saved atomically and can be resumed with the same
command on the same device. Use a new results directory for a different
build or seed. The reducer checks the sequence, hardware, commands, prompt
identity, graph counters and token counts. It exits nonzero on a missed
performance gate after writing the tables. Always retain the raw files.
The Rust quality checks, ARC, dual-device and sanitizer runs are independent
requirements. See [the phase report](../../docs/phase-9.2.1.md).

Finish building integration tests before freezing the server paths.
Cargo can replace the release executable when building test targets.
Check the hashes again before subsequent HTTP quality tests.

For a borderline result, repeat one balanced four-pair block on a fresh
T4 with the same binaries. Append `--models 3B --confirm single` to both
commands for the 3B single-client check. The confirmation uses a separate
`results/confirm-single` directory. Report both blocks of the original run
and the independent confirmation, even when they disagree.

## Phase 9.2.2

On a Tesla T4 the default is prefill alone, including with
`--all-features`. Other GPUs keep the original paths. Set
`VULK_T4_EXPERIMENT` **at build time** to replace the default with an
explicit list. For example, `mlp` disables optimized prefill while
`prefill,mlp` keeps it. Rebuild after changing the value. Use `baseline`
alone or a comma-separated list of `prefill`, `decode` and `mlp` without
spaces or duplicates. An empty string is invalid.

The [paired T4 results](../../docs/phase-9.2.2/t4-prefill.md) use these
variant labels. The build settings below apply to the current tree.

| Variant | Build setting | What changes |
|---|---|---|
| A | `baseline` | Phase 9.2 arithmetic and default GEMM selection |
| B | unset or `prefill` | Tiled channel layout, score shortcut and eligible wide tiles |
| C | `mlp` | Two 128-row FP16 projection overrides |
| D | `prefill,mlp` | B and C with the original decode |
| E | `prefill,decode,mlp` | Full 9.2.2 path, including the partition scan |

The `decode` switch controls both the shared partition arithmetic and wide
page loads. Compare D with E to isolate that group of changes. Compare A
and E with the frozen servers before treating either as interchangeable
with a previous release. Use separately named Cargo targets and immutable
copies of each server. Keep the same context allowance within a comparison.
A 3,968-token prompt with 256 new tokens needs at least 4,224 positions.

With the same build setting, run the ignored 3B decode and extended-window
quality tests. Their route counters cover direct test launches and both
projection shapes. A rejected GEMM override fails the diagnostic. Captured
graph replay is checked separately. The standalone attention probe always
profiles the experimental kernels.

New recovery records carry a checksum over the collected fields. This
detects accidental edits. It cannot authenticate the producer. Unsealed
records must match the committed 9.2.1 or 9.2.2 ZIP entries byte for byte.

Use the Phase 9.2.1 procedure and the same fixed ceilings and floors. Keep
the Phase 9.2 control, the frozen 9.2.1 candidate for diagnostics, and the
new worktree in separate directories with separate Cargo target directories.
Build all test targets before copying the release servers to their final
paths. Check each executable's SHA-256 before and after the comparison.
The legacy engine pair must also have distinct hashes.

For the single-row diagnostic, use the same T4, models and environment
as the quality suite. Run from the candidate directory. Set
`VULK_T4_EXPERIMENT=prefill,decode,mlp` for the full candidate or leave
it unset to test the new default.

```bash
export CUDA_VISIBLE_DEVICES=0
tests=(cargo test --locked --release --all-features)
flags=(--ignored --nocapture --test-threads=1)
"${tests[@]}" --lib phase922_decode_profile -- "${flags[@]}"
"${tests[@]}" --test long_context phase9_long_graph_transitions -- "${flags[@]}"
for tool in memcheck racecheck synccheck initcheck; do
    CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER="compute-sanitizer --tool $tool --error-exitcode 97" \
        "${tests[@]}" --lib long_attention_matches -- "${flags[@]}"
done
```

The diagnostic overwrites the same position with the same input in both
orders. It requires every logit to be finite and bit-identical across
direct and graph execution. Each `decode_profile` line has an absolute
position followed by CUDA event times in milliseconds. In detailed direct
execution, `kv_scan` covers the partition scan and `attention` covers
the merge or the unsplit kernel. The context report adds them before
taking a median. A graph replay records the whole forward pass. Keep
this diagnostic separate from HTTP timing.

Use the normal `recovery.py run` and `reduce` commands above on an otherwise
idle device. Include `telemetry.py` if copying the harness. The CPU-side
sampler brackets each target warm-up, measured request and timed burst.
Each sample contains elapsed seconds, device and process bytes, SM MHz,
temperature in Celsius and GPU utilization. Parallel arrays record power
in watts, memory MHz and the raw NVML clock event mask. An unsupported
mask is null. The reducer checks timestamps and array lengths and rejects
mixing traced and legacy runs. Never discard a run based on its clocks.

### Verified comparisons

Place `builds.json` beside the `base` and `run` directories. Supply one
entry per executable with its SHA-256 in `binary`, source revision (include
the patch hash for a dirty tree) in `revision`, compiler and options in
`flags`, and the build-time experiment in `experiment` (null for unset).
Include a `llama` entry for the three-server release run. The runner checks
the hashes, fingerprints the models, tokenizers, workloads, GGUFs and Python
sources, and records the environment in `manifest.json`. Keep that file
with the raw results. Confirmation requires the original manifest and
allows a subset of its models on another GPU. Use a fresh output directory
for the older compare.py commands.

For a separate same-source pair, set `base` to `baseline`, leave `run`
unset and omit the llama entry. Use identical release flags. Pass
`--same-head` to both recovery commands in a different results directory.
This comparison reports timing and output parity separately from the
frozen 9.2 and llama.cpp gates. Single-client deterministic response
differences stop the run after timing. See `parity.csv` for batched changes.
HTTP text hashes cannot establish original token identity. The transition
test records ID digests by model, schedule, length and graph mode.

Expose one GPU. The runner resolves CUDA device zero to its NVML UUID and
checks server residency before warmup. The sampler waits 100 ms between
observations. Allow at most 300 ms from start to first sample, between
samples and from last sample to finish. Two extra periods allow for host
scheduling and NVML calls. Offsets have 0.1 ms rounding tolerance. Current
runs must pass coverage checks on collection and replay. Historical ZIP
records keep their original checks only when their bytes match the archive.

The pressure test excludes round zero from latency, gap and counter
summaries. Retain all four measured rounds. The median averages the two
middle durations. Trusted-scope checks report skipped and prefilled
positions independently. Keep direct tile launches and graph replays
separate. A cold 2,048-token input ends with the chunk starting at 1,920.
The first eligible wide chunk starts at 2,048 on the 3B model.
