from photon_mlx_v4 import *


class HierGen:
    def __init__(self, w, cfg):
        self.w = w
        self.cfg = cfg
        self.levels = cfg["levels"]

        self.buffers = [[], []]
        self.encoder_caches = [{}, {}]
        self.decoder_caches = [{}, {}]

        self.contexts = [
            w[f"levels.{i}.start_latent"].reshape(1, 1, -1)
            for i in range(2)
        ]

    def decode_level(self, i, x):
        level = self.levels[i]
        prefix = f"levels.{i}"

        if not self.decoder_caches[i]:
            context = converter(
                self.contexts[i], self.w,
                prefix + ".converter",
                level["converter_width"]
            )

            transformer_stack(
                context, self.w,
                prefix + ".decoder",
                level["decoder"],
                caches=self.decoder_caches[i]
            )

        return transformer_stack(
            x, self.w,
            prefix + ".decoder",
            level["decoder"],
            caches=self.decoder_caches[i]
        )

    def advance(self, i, x):
        level = self.levels[i]
        prefix = f"levels.{i}"

        decoded = self.decode_level(i, x)
        self.buffers[i].append(x)

        if len(self.buffers[i]) == level["chunk_size"]:
            chunk = mx.concatenate(self.buffers[i], axis=1)

            h = chunker(
                chunk, self.w,
                prefix + ".chunker",
                level["chunk_size"]
            )

            h = transformer_stack(
                h, self.w,
                prefix + ".encoder",
                level["encoder"],
                caches=self.encoder_caches[i]
            )

            if i + 1 < len(self.levels):
                h = self.advance(i + 1, h)

            self.contexts[i] = h
            self.buffers[i] = []
            self.decoder_caches[i] = {}

        return decoded

    def step(self, token):
        x = self.w["embed.weight"][mx.array([[token]])]

        if self.cfg.get("scale_embeddings", False):
            x = x * self.cfg["d_token"] ** 0.5

        x = self.advance(0, x)
        x = rms_norm(x, self.w["final_norm.weight"])

        key = (
            "embed.weight"
            if self.cfg.get("tie_word_embeddings", True)
            else "lm_head.weight"
        )

        return linear(x, self.w[key])
