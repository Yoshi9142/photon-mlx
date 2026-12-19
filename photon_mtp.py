from photon_mlx_v4 import *


def mtp_predict(hidden, token, w, cfg):
    p = "mtp.0."

    e = w["embed.weight"][token]

    if cfg.get("scale_embeddings", False):
        e = e * cfg["d_token"] ** 0.5

    e = rms_norm(e, w[p+"norm_e.weight"])
    h = rms_norm(hidden, w[p+"norm_h.weight"])

    x = linear(
        mx.concatenate([h, e], axis=-1),
        w[p+"merge.weight"]
    )

    z = rms_norm(x, w[p+"attn_norm.weight"])

    x = x + swiglu(
        z,
        w[p+"ffn.w_gate.weight"],
        w[p+"ffn.w_up.weight"],
        w[p+"ffn.w_down.weight"]
    )

    x = rms_norm(x, w[p+"out_norm.weight"])

    return linear(x, w["lm_head.weight"])
