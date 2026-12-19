import sys
import time
from pathlib import Path
import mlx.core as mx

bits = int(sys.argv[1])
assert bits in (4, 8)

group_size = 64
src = Path("weights/photon-8b")
dst = Path(f"weights/photon-8b-q{bits}")
dst.mkdir(parents=True, exist_ok=True)

print("Loading BF16 weights...", flush=True)
w = mx.load(str(src / "model.safetensors"))

out = {}
count = 0
start = time.perf_counter()

for name, value in w.items():

    is_expert = (
        name.endswith(".experts.w_gate_up")
        or name.endswith(".experts.w_down")
    )

    is_linear = (
        value.ndim == 2
        and name.endswith(".weight")
        and name != "embed.weight"
        and ".router." not in name
        and ".attn.wkv_b." not in name
    )

    if is_expert:
        value = value.swapaxes(-1, -2)

    if (
        (is_expert or is_linear)
        and value.shape[-1] % group_size == 0
    ):
        q, scales, biases = mx.quantize(
            value,
            group_size=group_size,
            bits=bits
        )

        mx.eval(q, scales, biases)

        out[name] = q
        out[name + ".q_scales"] = scales
        out[name + ".q_biases"] = biases

        count += 1

        if count % 20 == 0:
            print(f"Quantized: {count}", flush=True)

    else:
        out[name] = value

mx.eval(*out.values())

print("Saving...", flush=True)

mx.save_safetensors(
    str(dst / "model.safetensors"),
    out,
    metadata={
        "bits": str(bits),
        "group_size": str(group_size),
        "mode": "affine"
    }
)

import shutil

for f in src.iterdir():
    if f.is_file() and f.suffix != ".safetensors":
        shutil.copy2(f, dst / f.name)

size = (dst / "model.safetensors").stat().st_size

print(f"Quantized tensors: {count}")
print(f"Model size: {size / 1024**3:.3f} GiB")
print(f"Elapsed: {time.perf_counter()-start:.2f} sec")
