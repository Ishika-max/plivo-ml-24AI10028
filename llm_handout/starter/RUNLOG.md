## Run 0 - baseline (unmodified train.py/model.py)
- Config: n_layer=4, n_head=4, n_embd=160, tie_weights=False, dropout=0.0, block_size=128
- Optimizer: Adam, lr=3e-4 constant, no warmup, no schedule, no clipping, no weight decay
- steps=2000, batch=8
- Result: bpb=2.3718, params=1,339,840
- Notes: this is the given baseline, unmodified.

## Run: BEST SO FAR - Adam + warmup/cosine LR + grad clip + batch=32 + lr=8e-4
- Config: n_layer=4, n_head=4, n_embd=160, tie_weights=False, init std=0.05 (unchanged from original), block_size=128
- Optimizer: plain Adam (no weight decay), warmup=100 steps then cosine decay to 0, grad clip max_norm=1.0
- steps=2000, batch=32, lr=8e-4
- Result: bpb=2.2645, params=1,339,840
- Notes: beats baseline (2.3718) by ~4.5% relative. Final train loss 1.62 nats vs baseline ~1.9 nats at step 2000 - the LR schedule + bigger batch gave a much steadier, lower training loss curve. AdamW's weight_decay was tested and removed - no clear benefit at this scale/step count. tie_weights=True was tested separately and consistently hurt (bpb 2.52-2.74) - likely because vocab_size=256 is too small for tying to save meaningful params, while still forcing the embedding matrix into a dual role that's hard to learn in only 2000 steps.

## Run: NEW BEST - char-level tokenizer + AdamW(wd=0.01) + schedule + clip + batch=32 + lr=8e-4
- Config: n_layer=4, n_head=4, n_embd=160, tie_weights=False, init std=0.05, block_size=128
- Tokenizer: character-level with byte fallback (vocab_size=816), built from train_corpus.txt distinct chars
- Optimizer: AdamW, weight_decay=0.01, betas=(0.9,0.95), warmup=100 + cosine decay, grad clip max_norm=1.0
- steps=2000, batch=32, lr=8e-4
- Result: bpb=1.9551, params=1,519,040 (eval used 112,853 tokens vs 159,224 for byte tokenizer - same text, 29% fewer tokens due to Devanagari collapsing from 3 tokens/char to 1)
- Notes: BEATS previous best (byte tokenizer, same hyperparams: 2.0148). Confirms hypothesis - byte-level tokenizer wastes ~2/3 of the "information budget" on Hindi text by splitting each Devanagari char into 3 tokens, cutting effective context in the 128-token window. Character-level tokenizer directly fixes this with a lossless byte-fallback design (verified round-trip on train/dev/unseen text).

## Run: NEW BEST - char tokenizer + AdamW + schedule + clip + batch=32 + SwiGLU MLP
- Config: n_layer=4, n_head=4, n_embd=160, tie_weights=False, init std=0.05, block_size=128
- MLP: SwiGLU gated MLP (LLaMA-style) instead of classic GELU MLP, hidden dim scaled 8/3*n_embd
- Tokenizer: character-level with byte fallback (vocab_size=816)
- Optimizer: AdamW, weight_decay=0.01, betas=(0.9,0.95), warmup=100+cosine decay, grad clip max_norm=1.0
- steps=2000, batch=32, lr=8e-4
- Result: bpb=1.9205, params=1,514,560
- Notes: beats char-tokenizer-only result (1.9551). SwiGLU gating gives the model more expressive per-position transformations at similar param budget vs standard GELU MLP - consistent with why modern LLMs (LLaMA, PaLM) adopted it over GPT-2 style MLPs.

## Run: Hindi oversampling (hindi_frac=0.4) on top of char tokenizer + SwiGLU + AdamW
- Same config as best run, plus: 40% of each batch sampled from Devanagari-heavy windows
  (527 windows found via 2000-token sliding window, >30% Devanagari threshold)
- Result: bpb=1.9244 vs 1.9205 without oversampling - essentially no improvement (slightly worse)
- Conclusion: oversampling Hindi regions did not help at this scale/step budget. Likely because
  the tokenizer fix already gives Hindi proportionally more effective context per window: the
  remaining gap is probably model capacity/step-budget limited rather than data-exposure limited.
  Reverted - final model uses uniform random sampling.
