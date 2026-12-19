from photon_hiergen_v4 import HierGen
from photon_mlx_v4 import *


class RecGen(HierGen):
    def advance(self, i, x):
        level = self.levels[i]
        prefix = f"levels.{i}"

        decoded = self.decode_level(i, x)

        # 下位階層では再構成結果を利用
        self.buffers[i].append(decoded if i == 0 else x)

        if len(self.buffers[i]) == level["chunk_size"]:
            chunk = mx.concatenate(self.buffers[i], axis=1)

            h = chunker(
                chunk, self.w,
                prefix + ".chunker",
                level["chunk_size"]
            )

            # 最上位階層だけエンコーダーを実行
            if i == len(self.levels) - 1:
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
