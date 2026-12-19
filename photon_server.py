import json
import time
import uuid
import threading

import mlx.core as mx
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from transformers import AutoTokenizer
from photon_hiergen_mtp import HierGenMTP
from photon_mtp import *
from photon_harmony import HarmonyDecoder
from photon_recgen import RecGen

import os

PRECISION = os.environ.get("PHOTON_PRECISION", "bf16")

if PRECISION not in ("bf16", "8", "4"):
    raise ValueError("PHOTON_PRECISION must be bf16, 8 or 4")

PATH = "weights/photon-8b"
MODEL = "photon-8b-mlx"

if PRECISION != "bf16":
    PATH += "-q" + PRECISION
    MODEL += "-q" + PRECISION

print(f"Loading {PRECISION} weights...", flush=True)

if PRECISION == "bf16":
    w = load_weights(PATH + "/model.safetensors")
else:
    import photon_mlx_quant as quant
    import photon_hiergen_v4
    import photon_hiergen_mtp
    import photon_mtp

    w = quant.load_quantized_weights(
        PATH + "/model.safetensors",
        int(PRECISION)
    )

    photon_hiergen_v4.linear = quant.linear
    photon_hiergen_mtp.linear = quant.linear
    photon_mtp.linear = quant.linear

mx.eval(*w.values())

cfg = json.load(open(PATH + "/model_config.json"))

tok = AutoTokenizer.from_pretrained(
    PATH,
    trust_remote_code=True,
    local_files_only=True
)

generation_cfg = json.load(
    open(PATH + "/generation_config.json")
)

STOP_IDS = set(generation_cfg["eos_token_id"])

app = FastAPI(title="PHOTON-MLX")
lock = threading.Lock()


@app.get("/v1/models")
def models():
    return {
        "object": "list",
        "data": [{
            "id": MODEL,
            "object": "model",
            "owned_by": "local"
        }]
    }


def generate_tokens(ids, temperature, max_tokens, use_mtp=True, mode="hiergen"):
    with lock:
        gen = RecGen(w, cfg) if mode == "recgen" else HierGenMTP(w, cfg)

        if mode == "recgen":
            use_mtp = False

        print(f"Mode: {mode}", flush=True)
        generated = 0
        accepted = 0
        attempts = 0
        finish = "length"

        try:
            if mode == "recgen":
                for tid in ids:
                    logits = gen.step(tid)
                    mx.eval(logits)
            else:
                logits = gen.step_many(ids)
            mx.eval(logits)
            start = time.perf_counter()

            while generated < max_tokens:
                scores = logits[0, -1].astype(mx.float32)

                if temperature <= 0:
                    token = mx.argmax(scores).item()
                else:
                    token = mx.random.categorical(
                        scores / temperature
                    ).item()

                if token in STOP_IDS:
                    finish = "stop"
                    break

                batch = [token]

                if (
                    use_mtp
                    and temperature <= 0
                    and generated + 1 < max_tokens
                    and len(gen.buffers[0])
                        < gen.levels[0]["chunk_size"] - 2
                ):
                    draft = mtp_predict(
                        gen.hidden[:, -1:, :],
                        mx.array([[token]]),
                        w, cfg
                    )

                    predicted = mx.argmax(draft[0, -1]).item()

                    out = gen.step_many([token, predicted])
                    mx.eval(out)

                    actual = mx.argmax(out[0, 0]).item()
                    attempts += 1

                    if predicted == actual:
                        accepted += 1
                        batch.append(predicted)
                        logits = out[:, -1:, :]
                    else:
                        gen.buffers[0].pop()

                        for cache in gen.decoder_caches[0].values():
                            cache["k"] = cache["k"][..., :-1, :]
                            cache["v"] = cache["v"][..., :-1, :]
                            cache["offset"] -= 1

                        gen.hidden = gen.hidden[:, :1, :]
                        logits = out[:, :1, :]
                else:
                    logits = gen.step(token)

                mx.eval(logits)

                for tid in batch:
                    if tid in STOP_IDS:
                        finish = "stop"
                        break

                    generated += 1
                    yield tid, None

                if finish == "stop":
                    break

            elapsed = time.perf_counter() - start

            print(
                f"Decode: {generated/max(elapsed, 1e-6):.2f} tok/s",
                flush=True
            )

            if attempts:
                print(
                    f"MTP acceptance: {accepted/attempts*100:.2f}%",
                    flush=True
                )

            yield None, finish

        finally:
            del gen
            mx.clear_cache()


@app.post("/v1/chat/completions")
def chat(req: dict):
    prompt = tok.apply_chat_template(
        conversation=req["messages"],
        tools=[],
        builtin_tools=[],
        tokenize=False,
        reasoning_effort="low",
        add_generation_prompt=True
    )

    temperature = float(req.get("temperature", 0.7))
    max_tokens = int(req.get("max_tokens", 256))

    ids = tok.encode(prompt, add_special_tokens=False)

    if len(ids) + max_tokens > cfg["max_seq_len"]:
        raise HTTPException(400, "Context length exceeded")

    request_id = "chatcmpl-" + uuid.uuid4().hex
    created = int(time.time())

    def chunk(delta, finish=None):
        data = {
            "id": request_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": MODEL,
            "choices": [{
                "index": 0,
                "delta": delta,
                "finish_reason": finish
            }]
        }

        return "data: " + json.dumps(
            data, ensure_ascii=False
        ) + "\n\n"

    if req.get("stream", False):

        def event_stream():
            generated = []
            decoder = HarmonyDecoder(tok)

            yield chunk({"role": "assistant"})

            iterator = generate_tokens(
                ids, temperature, max_tokens, req.get("mtp", True), req.get("mode", "hiergen")
            )

            try:
                for token, finish in iterator:
                    if token is None:
                        yield chunk({}, finish)
                        break

                    generated.append(token)

                    delta = decoder.feed(token)

                    if delta:
                        yield chunk(delta)

                yield "data: [DONE]\n\n"

            finally:
                iterator.close()

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no"
            }
        )

    generated = []
    finish = "length"

    for token, reason in generate_tokens(
        ids, temperature, max_tokens, req.get("mtp", True), req.get("mode", "hiergen")
    ):
        if token is None:
            finish = reason
            break

        generated.append(token)

    decoder = HarmonyDecoder(tok)
    message = {
        "role": "assistant",
        "content": "",
        "reasoning_content": ""
    }

    for token in generated:
        for key, value in decoder.feed(token).items():
            message[key] += value

    return {
        "id": request_id,
        "object": "chat.completion",
        "created": created,
        "model": MODEL,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish
        }],
        "usage": {
            "prompt_tokens": len(ids),
            "completion_tokens": len(generated),
            "total_tokens": len(ids) + len(generated)
        }
    }
