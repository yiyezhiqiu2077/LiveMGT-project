# Token reveal order

The figure summarizes when the mask-free EditMGT sampler commits tokens inside and outside the annotated edit region. The mask is used for analysis.

```bash
python -m evaluation.analysis.plot_mgm_motivation --data-dir /path/to/Inter-Edit \
  --output-dir outputs/vanilla_decode_order_quant_32 --num-samples 32
python -m evaluation.analysis.quantify_vanilla_decode_order --input-dir outputs/vanilla_decode_order_quant_32
python -m evaluation.analysis.plot_vanilla_decode_order_quantitative --input-dir outputs/vanilla_decode_order_quant_32
```

[Published figure](motivation_token_order/vanilla_decode_order_quantitative.png) · [Numerical curves](motivation_token_order/vanilla_decode_order_quantitative.json)
