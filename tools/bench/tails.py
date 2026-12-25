"""Follow up ambiguous short and mixed timings on two frozen Vulk binaries."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import compare
import context


def main():
    if not __debug__:
        raise RuntimeError("run with validation enabled")
    compare.nv.nvmlInit()
    device = compare.nv.nvmlDeviceGetHandleByIndex(0)
    compare.CASES = context.CASES
    inputs, tests = compare.prepare()
    prose = [t[2] for t in tests if t[0] == "prose"]
    assert len(prose) == 32
    builds = [("9.1", "base"), ("9.2", "final/run")]
    with ThreadPoolExecutor(8) as pool, Path("tails.jsonl").open("x") as out:
        for model, group in [("3B", "multi"), ("0.5B", "single")]:
            for pair in range(2):
                for phase, folder in builds if pair == 0 else builds[::-1]:
                    log = Path(f"tails-{model}-{pair}-{phase}.log")
                    print(log, flush=True)
                    assert not compare.nv.nvmlDeviceGetComputeRunningProcesses(device)
                    args = compare.command("vulk", model, group)
                    args[0] = f"{folder}/target/release/vulk-server"
                    with compare.server("vulk", model, group, log, args=args):
                        for profile in (
                            ["mixed", "prose"] if group == "multi" else ["single"]
                        ):
                            for i in range(-1, 3):
                                prompts = inputs[f"{group}-0-{pair}-{i}"]
                                length, outputs = 128, 128
                                if profile == "mixed":
                                    prompts = (
                                        prompts[:7] + inputs[f"multi-1-{pair}-{i}"][-1:]
                                    )
                                    length, outputs = [128] * 7 + [768], 32
                                if profile == "prose":
                                    start = (i + pair + 1) % 4 * 8
                                    prompts, outputs = prose[start : start + 8], 64
                                data = context.measure(
                                    pool, "vulk", prompts, length, outputs
                                )
                                if i >= 0:
                                    row = dict(
                                        model=model,
                                        phase=phase,
                                        pair=pair,
                                        trial=i,
                                        profile=profile,
                                        command=args,
                                        prompt_hash=compare.digest(json.dumps(prompts)),
                                        **data,
                                    )
                                    print(
                                        json.dumps(
                                            row, separators=(",", ":"), allow_nan=False
                                        ),
                                        file=out,
                                        flush=True,
                                    )


if __name__ == "__main__":
    main()
