# Baseline protocols

Native EditMGT uses the published WeiChow/EditMGT weights, mask-free inference, 36 steps, CFG 6 and reference strength 1.1. Regional scoring uses dataset masks. The unified evaluation entry sets these inference defaults when given `--backend vanilla`.

| Adapter | Source or conditioning |
| --- | --- |
| DreamLite-mobile | Official DreamLite inference at `e82c28a` and `carlofkl/DreamLite-mobile` weights. |
| ChordEdit | Official pipeline at `a33d8cc` with `stabilityai/sd-turbo`. PIE-Bench uses the source and target captions. Other datasets use the instruction as the target prompt. |
| SpotEdit | Official implementation at `85e3fda` and FLUX.2 Klein conditioning. |
| FLUX.2 Klein | Official 4B weights and Diffusers model pipeline. |
| Sparse-LaViDa | Official implementation at `3b59423`. |
| SwiftEdit and TurboEdit | Upstream model-specific inversion and editing routines. |
| NEP, Lumina-DiMOO, MMaDA-Parallel and UltraEdit | Upstream editing pipelines. UltraEdit uses the available region mask. |
| DICE and GIDE | Use source and target captions on PIE-Bench. For MagicBrush and Inter-Edit, BLIP captions the source and FLAN-T5 derives the target description from the caption and instruction. GIDE also consumes available subject annotations. |

See the adapters for model identifiers, precision, and exact preprocessing. Use the published paper protocols for rows sourced from the respective publications.
