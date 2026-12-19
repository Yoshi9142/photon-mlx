from photon_hiergen_v4 import HierGen
from photon_mtp import *


class HierGenMTP(HierGen):

    def step_many(self, tokens):
        outputs = []
        pos = 0

        while pos < len(tokens):
            level = self.levels[0]
            prefix = "levels.0"

            remaining = (
                level["chunk_size"] - len(self.buffers[0])
            )

            part = tokens[pos:pos + remaining]

            x = self.w["embed.weight"][mx.array([part])]

            if self.cfg.get("scale_embeddings", False):
                x = x * self.cfg["d_token"] ** 0.5

            decoded = self.decode_level(0, x)

            for j in range(len(part)):
                self.buffers[0].append(x[:, j:j+1, :])

            if len(self.buffers[0]) == level["chunk_size"]:
                chunk = mx.concatenate(self.buffers[0], axis=1)

                h = chunker(
                    chunk, self.w,
                    prefix + ".chunker",
                    level["chunk_size"]
                )

                h = transformer_stack(
                    h, self.w,
                    prefix + ".encoder",
                    level["encoder"],
                    caches=self.encoder_caches[0]
                )

                h = self.advance(1, h)

                self.contexts[0] = h
                self.buffers[0] = []
                self.decoder_caches[0] = {}

            outputs.append(decoded)
            pos += len(part)

        self.hidden = mx.concatenate(outputs, axis=1)

        h = rms_norm(
            self.hidden,
            self.w["final_norm.weight"]
        )

        return linear(h, self.w["lm_head.weight"])

    def step(self, token):
        return self.step_many([token])
