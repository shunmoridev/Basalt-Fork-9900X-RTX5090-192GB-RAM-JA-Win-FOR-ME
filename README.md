# Basalt FOR-ME

**Not for everyone. For me.**

This is an unofficial, highly opinionated personal fork of [Basalt](https://github.com/jesdga95/basalt), optimized specifically for my hardware and personal workloads.

## Looking for the original Basalt?

If you are looking for the official, general-purpose inference engine, please visit the original project:

- **Official repository:** https://github.com/jesdga95/basalt
- **Official website:** https://basalt.jgulfo.com
- **Official releases:** https://github.com/jesdga95/basalt/releases

The original README is kept in this repository as [README.upstream.md](README.upstream.md).

All credit for the original engine goes to the Basalt developers and contributors.

This fork is independently maintained and is not an official distribution of Basalt.
Please do not report issues with this fork to the upstream Basalt project.

## Target environment

- CPU: AMD Ryzen 9 9900X
- GPU: NVIDIA GeForce RTX 5090
- RAM: 192GB
- OS: Windows
- Workloads: Japanese-language generation, coding, creative writing, and experimental inference optimization.

## Project philosophy

- Performance over portability.
- Personal workloads over general-purpose compatibility.
- Selective integration of upstream improvements.
- Experimental optimizations without general compatibility guarantees.

This project is publicly available, but it is developed primarily for my own use.

## License

This fork is distributed under the same MIT License as upstream Basalt.
The original copyright notice (Copyright (c) 2026 Jesús Gulfo) is kept unchanged in [LICENSE](LICENSE), and third-party notices are in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).

The Haru-122B-A10B speech-to-speech support ([serve/haru](serve/haru), [docs/models/haru.md](docs/models/haru.md)) adapts parts of
[Haru](https://github.com/higurashi-ai/Haru) by Higurashi, licensed under the Apache License 2.0; see the Haru entry in
[THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES). This repository does not include the Haru package, its web client or the model
weights. They are obtained separately and remain under their own licenses.

**My hardware. My workloads. My rules.**
