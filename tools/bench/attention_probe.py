"""Kernel-only diagnosis. Run in the context.py environment on a single idle T4."""

import argparse
import csv
import ctypes as c
import math
import os
import sys
from pathlib import Path
from statistics import median

ptr = c.c_void_p


def page_order(n):
    count = (n + 15) // 16
    stride = 17 if math.gcd(17, count) == 1 else 1
    return [(i * stride + 7) % count for i in range(count)]


def histories(t):
    if t == 1:
        return [n + step for n in (2048, 3968) for step in range(1, 32)]
    return list(range(t, 3969, t))


def check(code):
    if code:
        raise RuntimeError(f"CUDA call failed with status {code}")


def kernel(root=Path("run/kernels")):
    driver = c.CDLL("libcuda.so.1")
    nv = c.CDLL("libnvrtc.so.12")
    source = (root / "phase0.cu").read_bytes()
    tiled = root / "prefill.cu"
    if tiled.is_file():
        source += b"\n" + tiled.read_bytes()
    # This probe profiles the candidate explicitly, independent of server defaults.
    if b"paged_gqa_parts4(" in source:
        source = b"#define VULK_PREFILL\n#define VULK_DECODE\n" + source
    program = ptr()
    check(nv.nvrtcCreateProgram(c.byref(program), source, b"phase0.cu", 0, None, None))
    opts = (c.c_char_p * 2)(
        b"--gpu-architecture=compute_75",
        ("-I" + os.environ["CUDA_INCLUDE_DIR"]).encode(),
    )
    if nv.nvrtcCompileProgram(program, len(opts), opts):
        size = c.c_size_t()
        check(nv.nvrtcGetProgramLogSize(program, c.byref(size)))
        log = c.create_string_buffer(size.value)
        check(nv.nvrtcGetProgramLog(program, log))
        check(nv.nvrtcDestroyProgram(c.byref(program)))
        raise RuntimeError(log.value.decode())
    size = c.c_size_t()
    check(nv.nvrtcGetPTXSize(program, c.byref(size)))
    ptx = c.create_string_buffer(size.value)
    check(nv.nvrtcGetPTX(program, ptx))
    check(nv.nvrtcDestroyProgram(c.byref(program)))
    mod = ptr()
    check(driver.cuModuleLoadData(c.byref(mod), ptx))

    def lookup(name):
        fn = ptr()
        check(driver.cuModuleGetFunction(c.byref(fn), mod, b"paged_gqa_" + name))
        return fn

    names = [b"half"]
    if tiled.is_file():
        names += [b"tile", b"parts", b"merge"]
    if b"paged_gqa_parts4(" in source:
        names += [b"tile4", b"parts4"]
    if b"paged_gqa_flash(" in source:
        names += [b"flash"]
    if b"paged_gqa_flash4(" in source:
        names += [b"flash4"]
    return {name: lookup(name) for name in names}


def test(fn, heads, dim, n, t, writer, *, sweep=False, contiguous=False):
    import torch
    from torch.nn.attention.bias import causal_lower_right
    from torch.nn.functional import scaled_dot_product_attention

    driver = c.CDLL("libcuda.so.1")

    # One contiguous suffix of a single sequence with a non-identity page map.
    def sample(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.float16)

    q = sample(t, heads, dim)
    order = page_order(n)
    if contiguous:
        order.sort()
    kv = sample(2, len(order), 16, 2, dim)
    if n % 16:
        kv[:, order[-1], n % 16 :].fill_(float("nan"))
    k, v = kv.unbind()
    pages = torch.tensor(order, device="cuda", dtype=torch.int32)
    rows = torch.zeros((t, 2), device="cuda", dtype=torch.int32)
    rows[:, 1] = torch.arange(n - t, n, device="cuda")
    out = torch.empty_like(q)
    stream = ptr(torch.cuda.current_stream().cuda_stream)

    def launch(name, blocks, warps, args, z=1, *, heads=heads):
        params = [
            ptr(a.data_ptr()) if isinstance(a, torch.Tensor) else c.c_uint(a)
            for a in args
        ]
        raw = (ptr * len(params))(*(c.addressof(x) for x in params))
        check(
            driver.cuLaunchKernel(
                fn[name], blocks, heads, z, 32 * warps, 1, 1, 0, stream, raw, None
            )
        )
        return out

    args = [q, k, v, pages, rows]

    def paged(w):
        return launch(b"half", t, w, [*args, 16, 2, dim, out])

    extra = []
    if b"tile" in fn and t == 128:
        tasks = torch.arange(0, t, 8, device="cuda", dtype=torch.int32) + (8 << 16)
        tile = b"tile4" if b"tile4" in fn and dim == 128 and n - t >= 2048 else b"tile"
        extra.append(
            ("tile", lambda: launch(tile, t // 8, 8, [*args, tasks, 2, dim, out]))
        )
    if b"flash" in fn and t == 128 and dim == 128 and heads == 16 and n - t >= 256:
        extra.append(
            (
                "flash",
                lambda: launch(b"flash", (t + 15) // 16, 2, [*args, t, 2, dim, out]),
            )
        )
    if b"flash4" in fn and t == 128 and dim == 128 and heads == 16 and n - t >= 256:
        extra.append(
            (
                "flash4",
                lambda: launch(
                    b"flash4",
                    (t + 15) // 16,
                    8,
                    [*args, t, 2, dim, out],
                    heads=heads // 4,
                ),
            )
        )
    parts4_active = b"parts4" in fn and dim == 128 and t == 1 and n > 512
    if b"parts" in fn and t == 1:
        scratch = torch.empty((heads, 8, dim + 2), device="cuda", dtype=torch.float32)

        def scan():
            if parts4_active:
                assert heads % 2 == 0 and (heads // 2) % 2 == 0
                launch(b"parts4", 1, 16, [*args, 2, dim, scratch], 8, heads=heads // 2)
            else:
                launch(b"parts", 1, dim // 32, [*args, 2, dim, scratch], 8)
            return scratch

        def merge():
            return launch(b"merge", 1, 1, [scratch, 8, dim, out])

        def partitioned():
            scan()
            return merge()

        extra.append(("parts8", partitioned))
        if sweep:
            extra.extend([("scan", scan), ("merge", merge)])

    def gather(x):
        return (
            x.index_select(0, pages)
            .view(-1, 2, dim)[:n]
            .repeat_interleave(heads // 2, dim=1)
            .transpose(0, 1)[None]
        )

    mask = causal_lower_right(t, n)

    def efficient():
        return (
            scaled_dot_product_attention(
                q.transpose(0, 1)[None], gather(k), gather(v), attn_mask=mask
            )[0]
            .transpose(0, 1)
            .contiguous()
        )

    weights = (
        q.transpose(0, 1).float() @ gather(k)[0].float().transpose(1, 2)
    ) / dim**0.5
    weights.masked_fill_(
        torch.ones((t, n), dtype=torch.bool, device="cuda").triu(n - t + 1), -torch.inf
    )
    reference = (weights.softmax(-1) @ gather(v)[0].float()).transpose(0, 1)
    controls = [(str(w), lambda w=w: paged(w)) for w in (1, 2, 4, 8)]
    if sweep:
        controls = [controls[-1 if t == 1 else 0]]
    else:
        controls.append(("gather_sdpa", efficient))
    flash_ref = None
    for label, op in controls + extra:
        # scan() returns its reusable FP32 scratch, so float() alone aliases replay.
        y = op().float().clone()
        if label == "8":
            split = y
        if label == "parts8":
            if parts4_active:
                assert (y - split).abs().max().item() < 0.005, (dim, n, "decode drift")
            else:
                assert torch.equal(y, split), (dim, n, "decode drift")
        if label == "1":
            single = y
        elif label == "tile":
            assert torch.equal(y, single), (dim, n, "prefill drift")
        elif label == "flash":
            flash_ref = y
        elif label == "flash4" and flash_ref is not None:
            assert torch.equal(y, flash_ref), (dim, n, "flash4 drift")
        check_out = merge().float() if label == "scan" else y
        if label in ("scan", "merge"):
            if parts4_active:
                assert (check_out - split).abs().max().item() < 0.005
            else:
                assert torch.equal(check_out, split)
        max_err = (check_out - reference).abs().max().item()
        assert max_err < 0.005, (label, t, n, dim, max_err)
        for _ in range(5):
            op()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            for _ in range(16):
                result = op()
        if label in ("scan", "parts8"):
            scratch.fill_(float("nan"))
        if label != "scan":
            out.fill_(float("nan"))
        graph.replay()
        assert torch.equal(result.float(), y), (label, "replay drift")
        if label == "scan":
            if parts4_active:
                assert (merge().float() - split).abs().max().item() < 0.005
            else:
                assert torch.equal(merge().float(), split), "replayed scan drift"
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        timings = []
        for _ in range(9):
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            timings.append(start.elapsed_time(end) * 1000 / 16)
        writer.writerow(
            [dim, heads, t, n, label, round(median(timings), 3), round(max_err, 7)]
        )
        sys.stdout.flush()


if __name__ == "__main__":
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--contiguous", action="store_true")
    args = parser.parse_args()
    if not __debug__ or torch.cuda.get_device_capability() != (7, 5):
        raise RuntimeError("use a T4 with Python assertions enabled")
    torch.manual_seed(92)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "width",
            "heads",
            "queries",
            "history_including_queries",
            "warps_or_control",
            "kernel_us",
            "max_error",
        ]
    )
    with (
        torch.inference_mode(),
        torch.cuda.stream(torch.cuda.Stream()),
        sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION),
    ):
        fn = kernel()
        for heads, dim in [(14, 64), (16, 128)]:
            for t in [128, 1]:
                for n in histories(t) if args.sweep else [128, 512, 2048, 4096, 8192]:
                    test(
                        fn,
                        heads,
                        dim,
                        n,
                        t,
                        writer,
                        sweep=args.sweep,
                        contiguous=args.contiguous,
                    )
