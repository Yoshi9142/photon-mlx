import mlx.core as mx
import mlx.nn as nn

def linear(x, w):
    return x @ w.T

def rms_norm(x, w, eps=1e-6):
    return mx.fast.rms_norm(x, w, eps)

def swiglu(x, gate, up, down):
    return linear(
        nn.silu(linear(x, gate)) * linear(x, up),
        down
    )

def attention(q, k, v, mask="causal"):
    return mx.fast.scaled_dot_product_attention(
        q, k, v,
        scale=q.shape[-1] ** -0.5,
        mask=mask
    )

def load_weights(path):
    return mx.load(path)

if __name__ == "__main__":
    w = load_weights(
        "weights/photon-250m/model.safetensors"
    )
    x = mx.ones((1, 512), dtype=mx.bfloat16)
    y = linear(x, w["embed.weight"])
    mx.eval(y)
    print("MLX演算成功:", y.shape)

def gqa(x, w, prefix, theta=500000, partial=0.5):
    b, t, _ = x.shape

    q = linear(x, w[prefix+".wq.weight"])
    k = linear(x, w[prefix+".wk.weight"])
    v = linear(x, w[prefix+".wv.weight"])

    q = q.reshape(b,t,8,64).transpose(0,2,1,3)
    k = k.reshape(b,t,2,64).transpose(0,2,1,3)
    v = v.reshape(b,t,2,64).transpose(0,2,1,3)

    q = rms_norm(q, w[prefix+".qnorm.weight"])
    k = rms_norm(k, w[prefix+".knorm.weight"])

    dims = int(64 * partial)
    q = mx.fast.rope(q, dims, traditional=False,
                     base=theta, scale=1.0, offset=0)
    k = mx.fast.rope(k, dims, traditional=False,
                     base=theta, scale=1.0, offset=0)

    y = attention(q,k,v)

    gate = mx.sigmoid(linear(
        x, w[prefix+".w_gate.weight"]
    ))
    gate = gate.transpose(0,2,1)[...,None]
    y = y * gate * 2.0

    y = y.transpose(0,2,1,3).reshape(b,t,512)
    return linear(y, w[prefix+".wo.weight"])

def mla(x, w, prefix, theta=500000):
    b, t, _ = x.shape

    def p(name):
        return w[prefix+"."+name+".weight"]

    q = linear(x, p("wq_a"))
    q = rms_norm(q, p("q_norm"))
    q = linear(q, p("wq_b"))
    q = q.reshape(b,t,8,96).transpose(0,2,1,3)

    kv = linear(x, p("wkv_a"))
    latent = rms_norm(kv[...,:128], p("kv_norm"))
    kr = kv[...,128:]

    kv = linear(latent, p("wkv_b"))
    kv = kv.reshape(b,t,8,128).transpose(0,2,1,3)

    kn = kv[...,:64]
    v = kv[...,64:]
    qn = q[...,:64]
    qr = q[...,64:]

    kr = kr[:,None,:,:]

    qr = mx.fast.rope(
        qr, 32, traditional=False,
        base=theta, scale=1.0, offset=0
    )
    kr = mx.fast.rope(
        kr, 32, traditional=False,
        base=theta, scale=1.0, offset=0
    )

    kr = mx.broadcast_to(kr,(b,8,t,32))
    q = mx.concatenate([qn,qr],axis=-1)
    k = mx.concatenate([kn,kr],axis=-1)

    y = attention(q,k,v)

    gate = mx.sigmoid(linear(x,p("w_gate")))
    y = y * gate.transpose(0,2,1)[...,None]

    y = y.transpose(0,2,1,3).reshape(b,t,512)
    return linear(y,p("wo"))

def moe(x, w, prefix, top_k=4):
    def p(name):
        return w[prefix+"."+name]

    scores = mx.sigmoid(
        linear(x, p("router.weight")).astype(mx.float32)
    )

    selection = scores + p("router.expert_bias")
    indices = mx.argsort(selection, axis=-1)[..., -top_k:]

    weights = mx.take_along_axis(scores, indices, axis=-1)
    weights = weights / mx.sum(weights, axis=-1, keepdims=True)
    weights = weights * 2.5

    gate_up = p("experts.w_gate_up")[indices]
    down = p("experts.w_down")[indices]

    h = mx.matmul(x[..., None, None, :], gate_up)
    gate, up = mx.split(h, 2, axis=-1)
    h = nn.silu(gate) * up
    h = mx.matmul(h, down).squeeze(-2)

    routed = mx.sum(
        h * weights[..., None].astype(h.dtype),
        axis=-2
    )

    shared = swiglu(
        x,
        p("shared.w_gate.weight"),
        p("shared.w_up.weight"),
        p("shared.w_down.weight")
    )

    return routed + shared

def transformer_block(x, w, prefix, cfg):
    def p(name):
        return w[prefix+"."+name]

    h = rms_norm(x, p("attn_norm.weight"))
    ac = cfg["attention"]

    if ac["kind"] == "mla":
        h = mla(h, w, prefix+".attn",
                theta=ac["rope_theta"])
    else:
        h = gqa(h, w, prefix+".attn",
                theta=ac["rope_theta"],
                partial=ac["rope_partial"],
        window=(
            None if cfg.get("full_attn_every", 0)
            and (int(prefix.rsplit(".",1)[-1])+1)
            % cfg["full_attn_every"] == 0
            else ac.get("window")
        ))

    x = x * p("res_attn") + h * p("out_attn")

    h = rms_norm(x, p("ffn_norm.weight"))
    fp = prefix+".ffn"

    if fp+".router.weight" in w:
        h = moe(h, w, fp,
                top_k=cfg["moe"]["top_k"], cfg=cfg["moe"])
    else:
        h = swiglu(
            h,
            w[fp+".w_gate.weight"],
            w[fp+".w_up.weight"],
            w[fp+".w_down.weight"]
        )

    return x * p("res_ffn") + h * p("out_ffn")


def transformer_stack(x, w, prefix, cfg):
    for i in range(cfg["n_layers"]):
        x = transformer_block(
            x, w, f"{prefix}.layers.{i}", cfg
        )
    return rms_norm(x, w[prefix+".norm.weight"])

def chunker(x, w, prefix, chunk_size=4):
    b, t, d = x.shape
    pad = (-t) % chunk_size

    x = rms_norm(x, w[prefix+".norm.weight"])

    if pad:
        x = mx.pad(x, [(0,0),(0,pad),(0,0)])

    x = x.reshape(b, -1, chunk_size*d)
    x = linear(x, w[prefix+".proj.weight"])
    return rms_norm(x, w[prefix+".out_norm.weight"])


def converter(x, w, prefix, width=4):
    b, t, d = x.shape
    x = rms_norm(x, w[prefix+".norm.weight"])
    x = linear(x, w[prefix+".fanout.weight"])
    x = x.reshape(b, t*width, d)

    kernel = w[prefix+".conv.weight"]
    kernel = kernel.transpose(0,2,1)

    x = mx.pad(x, [(0,0),(1,1),(0,0)])
    x = mx.conv1d(x, kernel, padding=0, groups=d)

    return rms_norm(x, w[prefix+".out_norm.weight"])

def photon_forward(ids, w, cfg):
    x = w["embed.weight"][ids]

    if cfg.get("scale_embeddings", False):
        x = x * (cfg["d_token"] ** 0.5)

    states = []

    for i, level in enumerate(cfg["levels"]):
        prefix = f"levels.{i}"
        states.append(x)

        x = chunker(
            x, w, prefix+".chunker",
            level["chunk_size"]
        )

        x = transformer_stack(
            x, w, prefix+".encoder",
            level["encoder"]
        )

    for i in reversed(range(len(cfg["levels"]))):
        level = cfg["levels"][i]
        prefix = f"levels.{i}"

        start = w[prefix+".start_latent"]
        start = mx.broadcast_to(
            start, (x.shape[0],1,x.shape[-1])
        )

        x = mx.concatenate(
            [start,x[:,:-1,:]], axis=1
        )

        x = converter(
            x,w,prefix+".converter",
            level["converter_width"]
        )

        target = states[i]
        x = x[:,:target.shape[1],:] * (0.25 if i == 0 else 0.1) + target

        x = transformer_stack(
            x,w,prefix+".decoder",
            level["decoder"]
        )

    x = rms_norm(x,w["final_norm.weight"])
    return linear(x,w["embed.weight"])

def photon_forward(ids, w, cfg):
    x = w["embed.weight"][ids]

    if cfg.get("scale_embeddings", False):
        x = x * (cfg["d_token"] ** 0.5)

    states = []

    # Bottom-up hierarchical encoding
    for i, level in enumerate(cfg["levels"]):
        prefix = f"levels.{i}"
        states.append(x)

        x = chunker(
            x, w, prefix+".chunker",
            level["chunk_size"]
        )

        x = transformer_stack(
            x, w, prefix+".encoder",
            level["encoder"]
        )

    # Top-down local decoding
    for i in reversed(range(len(cfg["levels"]))):
        level = cfg["levels"][i]
        prefix = f"levels.{i}"

        target = states[i]
        b, t, d = target.shape
        c = level["chunk_size"]
        r = level["converter_width"]
        n = (t + c - 1) // c

        start = w[prefix+".start_latent"]
        start = mx.broadcast_to(start, (b,1,d))

        latent = mx.concatenate(
            [start, x[:,:-1,:]], axis=1
        )[:,:n,:]

        # Independent conversion for each chunk
        latent = latent.reshape(b*n,1,d)

        context = converter(
            latent, w, prefix+".converter", r
        )

        pad = n*c-t

        if pad:
            target = mx.pad(
                target, [(0,0),(0,pad),(0,0)]
            )

        target = target.reshape(b*n,c,d)

        # Concatenate instead of adding
        local = mx.concatenate(
            [context,target], axis=1
        )

        local = transformer_stack(
            local, w, prefix+".decoder",
            level["decoder"]
        )

        x = local[:,r:,:]
        x = x.reshape(b,n*c,d)[:,:t,:]

    x = rms_norm(x,w["final_norm.weight"])
    return linear(x,w["embed.weight"])

def gqa(x, w, prefix, theta=500000, partial=0.5, window=None):
    b, t, d = x.shape

    hd = w[prefix+".qnorm.weight"].shape[0]
    nh = w[prefix+".wq.weight"].shape[0] // hd
    nk = w[prefix+".wk.weight"].shape[0] // hd

    q = linear(x, w[prefix+".wq.weight"])
    k = linear(x, w[prefix+".wk.weight"])
    v = linear(x, w[prefix+".wv.weight"])

    q = q.reshape(b,t,nh,hd).transpose(0,2,1,3)
    k = k.reshape(b,t,nk,hd).transpose(0,2,1,3)
    v = v.reshape(b,t,nk,hd).transpose(0,2,1,3)

    q = rms_norm(q, w[prefix+".qnorm.weight"])
    k = rms_norm(k, w[prefix+".knorm.weight"])

    dims = int(hd * partial)

    q = mx.fast.rope(q, dims, traditional=False,
                     base=theta, scale=1.0, offset=0)
    k = mx.fast.rope(k, dims, traditional=False,
                     base=theta, scale=1.0, offset=0)

    y = attention(q,k,v,window=window)

    gate = mx.sigmoid(linear(
        x, w[prefix+".w_gate.weight"]
    ))

    y = y * gate.transpose(0,2,1)[...,None] * 2.0
    y = y.transpose(0,2,1,3).reshape(b,t,nh*hd)

    return linear(y, w[prefix+".wo.weight"])


def mla(x, w, prefix, theta=500000):
    b, t, d = x.shape

    def p(name):
        return w[prefix+"."+name+".weight"]

    nh = p("w_gate").shape[0]
    rank = p("kv_norm").shape[0]
    rope_dim = p("wkv_a").shape[0] - rank
    qdim = p("wq_b").shape[0] // nh
    nope_dim = qdim - rope_dim
    kvdim = p("wkv_b").shape[0] // nh
    vdim = kvdim - nope_dim

    q = linear(x, p("wq_a"))
    q = rms_norm(q, p("q_norm"))
    q = linear(q, p("wq_b"))
    q = q.reshape(b,t,nh,qdim).transpose(0,2,1,3)

    kv = linear(x, p("wkv_a"))
    latent = rms_norm(kv[...,:rank], p("kv_norm"))
    kr = kv[...,rank:]

    kv = linear(latent, p("wkv_b"))
    kv = kv.reshape(b,t,nh,kvdim).transpose(0,2,1,3)

    kn = kv[...,:nope_dim]
    v = kv[...,nope_dim:]
    qn = q[...,:nope_dim]
    qr = q[...,nope_dim:]

    kr = kr[:,None,:,:]

    qr = mx.fast.rope(qr, rope_dim, traditional=False,
                     base=theta, scale=1.0, offset=0)
    kr = mx.fast.rope(kr, rope_dim, traditional=False,
                     base=theta, scale=1.0, offset=0)

    kr = mx.broadcast_to(kr,(b,nh,t,rope_dim))

    q = mx.concatenate([qn,qr],axis=-1)
    k = mx.concatenate([kn,kr],axis=-1)

    y = attention(q,k,v)

    gate = mx.sigmoid(linear(x,p("w_gate")))
    y = y * gate.transpose(0,2,1)[...,None]

    y = y.transpose(0,2,1,3).reshape(b,t,nh*vdim)

    return linear(y,p("wo"))


def converter(x, w, prefix, width=4):
    b, t, _ = x.shape
    d_out = w[prefix+".out_norm.weight"].shape[0]

    x = rms_norm(x, w[prefix+".norm.weight"])
    x = linear(x, w[prefix+".fanout.weight"])
    x = x.reshape(b, t*width, d_out)

    kernel = w[prefix+".conv.weight"].transpose(0,2,1)

    x = mx.pad(x, [(0,0),(1,1),(0,0)])
    x = mx.conv1d(x, kernel, padding=0, groups=d_out)

    return rms_norm(x, w[prefix+".out_norm.weight"])


def photon_forward(ids, w, cfg):
    x = w["embed.weight"][ids]

    if cfg.get("scale_embeddings", False):
        x = x * (cfg["d_token"] ** 0.5)

    states = []

    for i, level in enumerate(cfg["levels"]):
        prefix = f"levels.{i}"
        states.append(x)

        x = chunker(
            x, w, prefix+".chunker",
            level["chunk_size"]
        )

        x = transformer_stack(
            x, w, prefix+".encoder",
            level["encoder"]
        )

    for i in reversed(range(len(cfg["levels"]))):
        level = cfg["levels"][i]
        prefix = f"levels.{i}"

        target = states[i]
        b, t, d_out = target.shape

        c = level["chunk_size"]
        r = level["converter_width"]
        n = (t+c-1)//c

        d_latent = x.shape[-1]

        start = w[prefix+".start_latent"]
        start = mx.broadcast_to(start, (b,1,d_latent))

        latent = mx.concatenate(
            [start, x[:,:-1,:]], axis=1
        )[:,:n,:]

        latent = latent.reshape(b*n,1,d_latent)

        context = converter(
            latent, w, prefix+".converter", r
        )

        pad = n*c-t

        if pad:
            target = mx.pad(
                target, [(0,0),(0,pad),(0,0)]
            )

        target = target.reshape(b*n,c,d_out)

        local = mx.concatenate(
            [context,target], axis=1
        )

        local = transformer_stack(
            local, w, prefix+".decoder",
            level["decoder"]
        )

        x = local[:,r:,:]
        x = x.reshape(b,n*c,d_out)[:,:t,:]

    x = rms_norm(x,w["final_norm.weight"])

    if cfg.get("tie_word_embeddings", True):
        return linear(x,w["embed.weight"])

    return linear(x,w["lm_head.weight"])


def moe(x, w, prefix, top_k=4, cfg=None):
    cfg = cfg or {}

    def p(name):
        return w[prefix+"."+name]

    scores = mx.sigmoid(
        linear(x, p("router.weight")).astype(mx.float32)
    )

    selection = scores + p("router.expert_bias")

    n_groups = cfg.get("n_groups", 1)
    topk_groups = cfg.get("topk_groups", 1)

    if n_groups > 1:
        ne = selection.shape[-1]

        grouped = selection.reshape(
            *selection.shape[:-1],
            n_groups, ne // n_groups
        )

        group_scores = mx.sum(
            mx.sort(grouped, axis=-1)[..., -2:],
            axis=-1
        )

        selected = mx.argsort(
            group_scores, axis=-1
        )[..., -topk_groups:]

        mask = mx.any(
            selected[..., None] == mx.arange(n_groups),
            axis=-2
        )

        selection = mx.where(
            mask[..., None], grouped, -float("inf")
        ).reshape(selection.shape)

    indices = mx.argsort(
        selection, axis=-1
    )[..., -top_k:]

    weights = mx.take_along_axis(
        scores, indices, axis=-1
    )

    if cfg.get("norm_topk_prob", True):
        weights = weights / mx.sum(
            weights, axis=-1, keepdims=True
        )

    weights = weights * cfg.get(
        "routed_scaling_factor", 2.5
    )

    d = x.shape[-1]
    k = indices.shape[-1]

    flat_x = x.reshape(-1, 1, d)
    flat_idx = indices.reshape(-1)

    token_idx = mx.repeat(
        mx.arange(flat_x.shape[0]), k
    )

    h = mx.gather_mm(
        flat_x,
        p("experts.w_gate_up"),
        lhs_indices=token_idx,
        rhs_indices=flat_idx
    )

    gate, up = mx.split(h, 2, axis=-1)
    h = nn.silu(gate) * up

    h = mx.gather_mm(
        h,
        p("experts.w_down"),
        rhs_indices=flat_idx
    )

    h = h.reshape(*x.shape[:-1], k, d)

    routed = mx.sum(
        h * weights[..., None].astype(h.dtype),
        axis=-2
    )

    shared = swiglu(
        x,
        p("shared.w_gate.weight"),
        p("shared.w_up.weight"),
        p("shared.w_down.weight")
    )

    return routed + shared


def attention(q, k, v, mask="causal", window=None):
    if window is not None:
        t = q.shape[-2]
        s = k.shape[-2]

        qi = mx.arange(t)[:, None]
        ki = mx.arange(s)[None, :]

        allowed = (ki <= qi) & (ki > qi-window)

        mask = mx.where(
            allowed, 0.0, -float("inf")
        ).astype(q.dtype)

    return mx.fast.scaled_dot_product_attention(
        q, k, v,
        scale=q.shape[-1]**-0.5,
        mask=mask
    )




def cached_attention(q, k, v, cache=None, window=None):
    if cache is not None:
        if "k" in cache:
            k = mx.concatenate([cache["k"], k], axis=-2)
            v = mx.concatenate([cache["v"], v], axis=-2)

        cache["k"] = k
        cache["v"] = v
        cache["offset"] = k.shape[-2]

    return mx.fast.scaled_dot_product_attention(
        q, k, v,
        scale=q.shape[-1] ** -0.5,
        mask="causal",
        window_size=window if window is not None else -1
    )

def gqa(x, w, prefix, theta=500000, partial=0.5, window=None, cache=None):
    b, t, d = x.shape

    hd = w[prefix+".qnorm.weight"].shape[0]
    nh = w[prefix+".wq.weight"].shape[0] // hd
    nk = w[prefix+".wk.weight"].shape[0] // hd

    q = linear(x, w[prefix+".wq.weight"])
    k = linear(x, w[prefix+".wk.weight"])
    v = linear(x, w[prefix+".wv.weight"])

    q = q.reshape(b,t,nh,hd).transpose(0,2,1,3)
    k = k.reshape(b,t,nk,hd).transpose(0,2,1,3)
    v = v.reshape(b,t,nk,hd).transpose(0,2,1,3)

    q = rms_norm(q, w[prefix+".qnorm.weight"])
    k = rms_norm(k, w[prefix+".knorm.weight"])

    dims = int(hd * partial)

    q = mx.fast.rope(q, dims, traditional=False,
                     base=theta, scale=1.0, offset=cache.get("offset", 0) if cache is not None else 0)
    k = mx.fast.rope(k, dims, traditional=False,
                     base=theta, scale=1.0, offset=cache.get("offset", 0) if cache is not None else 0)

    y = cached_attention(q,k,v,cache,window)

    gate = mx.sigmoid(linear(
        x, w[prefix+".w_gate.weight"]
    ))

    y = y * gate.transpose(0,2,1)[...,None] * 2.0
    y = y.transpose(0,2,1,3).reshape(b,t,nh*hd)

    return linear(y, w[prefix+".wo.weight"])

def mla(x, w, prefix, theta=500000, cache=None):
    b, t, d = x.shape

    def p(name):
        return w[prefix+"."+name+".weight"]

    nh = p("w_gate").shape[0]
    rank = p("kv_norm").shape[0]
    rope_dim = p("wkv_a").shape[0] - rank
    qdim = p("wq_b").shape[0] // nh
    nope_dim = qdim - rope_dim
    kvdim = p("wkv_b").shape[0] // nh
    vdim = kvdim - nope_dim

    q = linear(x, p("wq_a"))
    q = rms_norm(q, p("q_norm"))
    q = linear(q, p("wq_b"))
    q = q.reshape(b,t,nh,qdim).transpose(0,2,1,3)

    kv = linear(x, p("wkv_a"))
    latent = rms_norm(kv[...,:rank], p("kv_norm"))
    kr = kv[...,rank:]

    kv = linear(latent, p("wkv_b"))
    kv = kv.reshape(b,t,nh,kvdim).transpose(0,2,1,3)

    kn = kv[...,:nope_dim]
    v = kv[...,nope_dim:]
    qn = q[...,:nope_dim]
    qr = q[...,nope_dim:]

    kr = kr[:,None,:,:]

    qr = mx.fast.rope(qr, rope_dim, traditional=False,
                     base=theta, scale=1.0, offset=cache.get("offset", 0) if cache is not None else 0)
    kr = mx.fast.rope(kr, rope_dim, traditional=False,
                     base=theta, scale=1.0, offset=cache.get("offset", 0) if cache is not None else 0)

    kr = mx.broadcast_to(kr,(b,nh,t,rope_dim))

    q = mx.concatenate([qn,qr],axis=-1)
    k = mx.concatenate([kn,kr],axis=-1)

    y = cached_attention(q,k,v,cache)

    gate = mx.sigmoid(linear(x,p("w_gate")))
    y = y * gate.transpose(0,2,1)[...,None]

    y = y.transpose(0,2,1,3).reshape(b,t,nh*vdim)

    return linear(y,p("wo"))

def transformer_block(x, w, prefix, cfg, cache=None):
    def p(name):
        return w[prefix+"."+name]

    h = rms_norm(x, p("attn_norm.weight"))
    ac = cfg["attention"]

    if ac["kind"] == "mla":
        h = mla(h, w, prefix+".attn",
                theta=ac["rope_theta"], cache=cache)
    else:
        h = gqa(h, w, prefix+".attn",
                theta=ac["rope_theta"],
                partial=ac["rope_partial"], cache=cache,
        window=(
            None if cfg.get("full_attn_every", 0)
            and (int(prefix.rsplit(".",1)[-1])+1)
            % cfg["full_attn_every"] == 0
            else ac.get("window")
        ))

    x = x * p("res_attn") + h * p("out_attn")

    h = rms_norm(x, p("ffn_norm.weight"))
    fp = prefix+".ffn"

    if fp+".router.weight" in w:
        h = moe(h, w, fp,
                top_k=cfg["moe"]["top_k"], cfg=cfg["moe"])
    else:
        h = swiglu(
            h,
            w[fp+".w_gate.weight"],
            w[fp+".w_up.weight"],
            w[fp+".w_down.weight"]
        )

    return x * p("res_ffn") + h * p("out_ffn")


def transformer_stack(x, w, prefix, cfg, caches=None):
    for i in range(cfg["n_layers"]):
        cache = None
        if caches is not None:
            cache = caches.setdefault(i, {})

        x = transformer_block(
            x, w, f"{prefix}.layers.{i}",
            cfg, cache=cache
        )

    return rms_norm(x, w[prefix+".norm.weight"])



def mla(x, w, prefix, theta=500000, cache=None):
    b, t, d = x.shape

    def p(name):
        return w[prefix+"."+name+".weight"]

    nh = p("w_gate").shape[0]
    rank = p("kv_norm").shape[0]
    rope_dim = p("wkv_a").shape[0] - rank
    qdim = p("wq_b").shape[0] // nh
    nope_dim = qdim - rope_dim
    kvdim = p("wkv_b").shape[0] // nh
    vdim = kvdim - nope_dim

    offset = cache.get("offset", 0) if cache is not None else 0

    q = linear(x, p("wq_a"))
    q = rms_norm(q, p("q_norm"))
    q = linear(q, p("wq_b"))
    q = q.reshape(b,t,nh,qdim).transpose(0,2,1,3)

    kv = linear(x, p("wkv_a"))
    latent = rms_norm(kv[...,:rank], p("kv_norm"))
    kr = kv[...,rank:][:,None,:,:]

    qn = q[...,:nope_dim]
    qr = q[...,nope_dim:]

    qr = mx.fast.rope(
        qr, rope_dim, traditional=False,
        base=theta, scale=1.0, offset=offset
    )

    kr = mx.fast.rope(
        kr, rope_dim, traditional=False,
        base=theta, scale=1.0, offset=offset
    )

    if cache is not None:
        if "latent" in cache:
            latent = mx.concatenate(
                [cache["latent"], latent], axis=1
            )
            kr = mx.concatenate(
                [cache["kr"], kr], axis=2
            )

        cache["latent"] = latent
        cache["kr"] = kr
        cache["offset"] = offset + t

    # MLA weight absorption
    wk = p("wkv_b").reshape(nh, kvdim, rank)
    wkn = wk[:,:nope_dim,:]
    wv = wk[:,nope_dim:,:]

    q_abs = mx.matmul(qn, wkn)

    q_abs = mx.concatenate([q_abs, qr], axis=-1)

    latent_kv = latent[:,None,:,:]
    k_abs = mx.concatenate([latent_kv, kr], axis=-1)

    y = mx.fast.scaled_dot_product_attention(
        q_abs, k_abs, latent_kv,
        scale=qdim ** -0.5,
        mask="causal"
    )

    y = mx.matmul(y, wv.transpose(0,2,1))

    gate = mx.sigmoid(linear(x,p("w_gate")))
    y = y * gate.transpose(0,2,1)[...,None]

    y = y.transpose(0,2,1,3).reshape(b,t,nh*vdim)

    return linear(y,p("wo"))
