Best config: character-level tokenizer (vocab=816, byte-fallback, lossless) + SwiGLU gated MLP
+ AdamW (wd=0.01) with 100-step warmup and cosine decay + gradient clipping (max_norm=1.0),
batch=32, lr=8e-4, 2000 steps. Achieved bpb=1.9205 vs baseline 2.3718 (~19% relative improvement).
The single biggest lever was the tokenizer: Devanagari characters cost 3 bytes/tokens each under
byte-level encoding, so Hindi (14% of corpus characters) consumed 33% of the token budget,
effectively shrinking the model's 128-token context window for Hindi text threefold; switching to
character-level tokens with byte fallback fixed this while staying provably lossless (verified
round-trip on train, dev, and unseen multilingual text). SwiGLU MLP (LLaMA-style gated MLP)
outperformed the classic GELU MLP at similar parameter cost. Weight tying and aggressive residual-init
scaling both hurt performance here - likely because vocab_size is too small (256-816) for tying's
parameter savings to outweigh the cost of forcing one matrix to serve two roles in only 2000 steps.
Hindi-oversampling (40% of batches from Devanagari-heavy windows) gave no improvement (1.9244 vs
1.9205), suggesting the remaining gap is more capacity/step-budget limited than data-exposure limited.
With one more day: I'd implement a proper trained BPE tokenizer (abandoned due to slow pure-Python
training) which could compress sequences further than character-level alone, and try RoPE positional
embeddings instead of learned absolute positions.
