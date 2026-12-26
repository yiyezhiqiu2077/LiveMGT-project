# Single-image editing

Use `--steps 18` with a full SFT Transformer checkpoint and `--steps 1` with an EMA export or complete CBC checkpoint. See the [quick start](../README.md#quick-start) for commands and the Python API.

Output defaults to the source dimensions. Use `--output-size model` for the generation dimensions, or `--dtype fp32` on devices without BF16 support.
