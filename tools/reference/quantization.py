"""Independent NumPy reference for projection storage and reconstruction."""

import numpy as np
from safetensors.numpy import save_file

GROUP = 128


def quantize(weights, precision):
    """Return signed codes, stored FP16 scales and the FP16 weights seen by GEMM."""
    limit = {"int8": 127, "int4": 7}[precision]
    rows, cols = weights.shape
    if not (
        rows and cols and weights.dtype == np.float16 and np.isfinite(weights).all()
    ):
        raise ValueError("expected a nonempty finite FP16 matrix")
    values = np.pad(weights, ((0, 0), (0, -cols % GROUP))).astype(np.float32)
    values = values.reshape(rows, -1, GROUP)
    peak = np.max(np.abs(values), axis=2, keepdims=True)
    scales = np.maximum(peak / limit, 2.0**-24).astype(np.float16)
    scales[peak == 0] = 1
    # The nearest half scale can overflow after multiplication by the largest code.
    with np.errstate(over="ignore"):
        overflow = np.isinf((scales.astype(np.float32) * limit).astype(np.float16))
    scales[overflow] = np.nextafter(scales[overflow], np.float16(0))
    codes = np.rint(values / scales).clip(-limit, limit).astype(np.int8)
    restored = (codes * scales.astype(np.float32)).astype(np.float16)
    return (
        codes.reshape(rows, -1)[:, :cols],
        scales[:, :, 0],
        restored.reshape(rows, -1)[:, :cols],
    )


def packing_fixture(out):
    # Cross a group boundary with an odd stride. Include both ties, zero groups,
    # the smallest subnormal and the largest finite FP16 values.
    weights = np.zeros((5, 129), dtype=np.float16)
    weights[0, :5] = [7, -2.5, -1.5, 1.5, 2.5]
    weights[1, :5] = [127, -2.5, -1.5, 1.5, 2.5]
    weights[2, :] = np.linspace(-1.75, 3.75, 129)
    weights[3, :2] = [-65504, 65504]
    weights[4, -1] = -(2.0**-24)
    data = {"input": weights}
    for precision in ("int8", "int4"):
        codes, scales, restored = quantize(weights, precision)
        packed = codes.view(np.uint8)
        if precision == "int4":
            padded = np.pad(packed & 15, ((0, 0), (0, 1)))
            packed = padded[:, ::2] | (padded[:, 1::2] << 4)
        data[f"{precision}_bytes"] = np.ascontiguousarray(packed)
        data[f"{precision}_scales"] = scales
        data[f"{precision}_weights"] = np.ascontiguousarray(restored)
    save_file(data, out / "quality-packing.safetensors")
