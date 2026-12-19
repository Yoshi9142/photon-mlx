# PHOTON-MLX

Experimental PHOTON inference engine for Apple Silicon.

## Features

- Native MLX inference
- Hierarchical KV cache
- MLA weight absorption
- HierGen and experimental RecGen
- Multi-token prediction (MTP)
- BF16, 8-bit and 4-bit quantization
- OpenAI-compatible API

## Performance

Mac Studio M5 Ultra, 96 GB unified memory.

| Precision | HierGen + MTP | RecGen |
|---|---:|---:|
| BF16 | 330.48 tok/s | 434.56 tok/s |
| 8-bit | 400.35 tok/s | 493.99 tok/s |
| 4-bit | 417.29 tok/s | 533.22 tok/s |

## Installation

    pip install .
    photon-mlx download --bits 4
    photon-mlx serve --bits 4

## Model

ChiTako/unofficial-photon-repro-ja-8b-a1b-v3

Model weights are downloaded separately.

## Limitations

Experimental implementation.
Exact upstream compatibility and quantization accuracy
have not been fully validated.

## License

Apache 2.0

This is an unofficial project inspired by Fujitsu PHOTON research.
