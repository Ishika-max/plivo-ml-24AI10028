## Run 0 - baseline (unmodified train.py/model.py)
- Config: n_layer=4, n_head=4, n_embd=160, tie_weights=False, dropout=0.0, block_size=128
- Optimizer: Adam, lr=3e-4 constant, no warmup, no schedule, no clipping, no weight decay
- steps=2000, batch=8
- Result: bpb=2.3718, params=1,339,840
- Notes: this is the given baseline, unmodified.
