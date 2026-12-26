# Context feature similarity

The block and sampling-step plots show the mean cosine similarity of aligned text and source-image tokens across 32 Inter-Edit examples. The adjacent-block plot uses the same captures.

First collect the dense EditMGT trajectories with `evaluation.analysis.plot_mgm_motivation`. Then pass the generated metadata to `evaluation.analysis.plot_vanilla_condition_feature_similarity --source-metadata`. The capture uses 36 steps, CFG 6, BF16 and mask-free inference.

[Context similarity](vanilla_condition_similarity.png) · [Adjacent features](vanilla_condition_adjacent.png)
