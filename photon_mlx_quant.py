import inspect
import mlx.core as mx
import photon_mlx_v4 as base

from photon_mlx_v4 import *

QUANT = {}

def load_quantized_weights(path, bits):
    w = mx.load(path)
    QUANT.clear()

    for name in list(w):
        if name.endswith(".q_scales"):
            key = name[:-len(".q_scales")]

            QUANT[id(w[key])] = (
                w[name],
                w[key + ".q_biases"],
                bits
            )

    return w


def linear(x, w):
    q = QUANT.get(id(w))

    if q is None:
        return x @ w.T

    scales, biases, bits = q

    return mx.quantized_matmul(
        x, w, scales, biases,
        transpose=True,
        group_size=64,
        bits=bits
    )


def gather_mm(x, w, **kwargs):
    q = QUANT.get(id(w))

    if q is None:
        return mx.gather_mm(x, w, **kwargs)

    scales, biases, bits = q

    return mx.gather_qmm(
        x, w, scales, biases,
        transpose=True,
        group_size=64,
        bits=bits,
        **kwargs
    )


source = inspect.getsource(base.moe)
source = source.replace("mx.gather_mm(", "gather_mm(")

exec(source, globals())

base.linear = linear
base.moe = moe
