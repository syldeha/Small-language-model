# Training experiments

I trained a 16-layer language model on FineWeb-Edu to see how quickly it learns on a single GPU. The best validation loss so far was **4.6759** with full attention, a shortcut from the token embeddings and a squared ReLU feed-forward layer.

At 512 tokens, replacing 12 attention layers with Gated DeltaNet gave a similar loss. At the last evaluation, full attention scored 4.6852 and the hybrid scored 4.6945. The open question is how much memory the hybrid can save when decoding longer sequences.

## Setup

- LiquidAI LFM2.5 tokenizer, 64,400 tokens. Model width 1,024. Seed 2000.
- BF16 mixed precision, AdamW and Muon. One update includes a step from each optimizer.
- 16,384 training tokens per update. The later runs used 16 sequences of 512 tokens and two accumulation steps.
- Validation uses the same 128 windows of 512 targets. Lower cross-entropy is better.
- Short runs stop after 100 updates. Longer runs use 1,000 updates (16.384M tokens). Both use the same 1,000-update schedule with 100 warmup updates.

I used one seed throughout. The results below show how the runs compared on this data. I have yet to check whether the smaller differences hold across seeds.

## Training speed on the RTX 4000 Ada

I kept the number of tokens per update fixed and increased the microbatch size as memory allowed. The table shows the median training throughput after the first 20 updates. Validation and checkpoint time are excluded.

| Run | Change | Tokens/s | Peak GiB | Validation loss at 100 |
| --- | --- | ---: | ---: | ---: |
| B0 | BF16, 4 sequences × 8 batches | 14,781 | 7.3 | 6.6706 |
| S1a | Causal flag with explicit mask | 15,109 | 7.3 | 6.6746 |
| S1 | Remove the explicit mask | 15,516 | 7.3 | 6.6670 |
| S2 | Compile the model | 19,190 | 6.4 | 6.6622 |
| S4 | 8 sequences × 4 batches | 21,751 | 8.7 | 6.6764 |
| S4b | 16 sequences × 2 batches | 22,502 | 13.4 | 6.6698 |
| S3a | Compile Muon | 23,493 | 13.4 | 6.6589 |
| S3b | Fuse AdamW | 24,075 | 13.4 | 6.6661 |

After 1,000 updates, validation loss was 4.7350 for B0 and 4.7366 for the optimized run (B1). Both reached 4.85 by the evaluation at update 800. B1 ran at roughly 16k tokens/s early on and 24k later, so a single median overstates how fast the first part ran.

Two other tests were slower. Chunked cross-entropy with a batch of 32 reached 17,579 tokens/s. An isolated output-layer benchmark took 73 ms in FP8 including conversions and 48 ms in BF16 for 8,192 tokens.

## Full attention

The largest gain came from giving each block a learned scalar that controls how much of the original token embedding it adds back. The shortcut alone lowered validation loss by 0.057 compared with B1.

| Run | Change | Validation loss at 1,000 |
| --- | --- | ---: |
| B1 | Optimized baseline | 4.7366 |
| L1a | Muon learning rate of 0.0012 | 4.7537 |
| L5 | Replace SwiGLU with squared ReLU, width 3,072 | 4.7296 |
| L6 | Add the embedding shortcut | 4.6796 |
| L6 + L5 | Combine the shortcut and squared ReLU | **4.6759** |
| L7 | Add cautious weight decay in Muon | 4.6776 |
| L2 | Initialize attention output projections at zero | 4.6850 |
| A1 | Repeat the full-attention model for the hybrid comparison | 4.6852 |

B1 ran on an RTX 4000 Ada. The later full-attention runs used an RTX 3090. The GPU was shared during A1, so I excluded its timing.

## Replacing 12 attention layers

The experimental model keeps grouped-query attention in blocks 4, 8, 12 and 16. The other blocks use the [FLA](https://github.com/fla-org/flash-linear-attention) delta rule. These layers use 16 key and value heads instead of eight, adding about 12.6M projection weights. The hybrid runs used a local implementation based on commit `ca0b81e`.

| Run | GPU | 200 updates | 400 | 600 | 800 | 1,000 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A1 · Full attention | RTX 3090 | 5.9023 | 5.2935 | 4.9883 | 4.7842 | 4.6852 |
| A3a · Delta rule | RTX A5000 | 5.9495 | 5.3461 | 5.0307 | 4.8321 | 4.7370 |
| A3b · Add short convolutions | RTX A5000 | 5.8897 | 5.3351 | 5.0165 | 4.8119 | — |
| A3c · Use FLA convolutions | RTX A5000 | 5.8928 | 5.3386 | 5.0169 | 4.8141 | 4.7098 |
| A3d · Add the forget gate | RTX A5000 | 5.8484 | 5.3106 | 5.0040 | 4.7963 | 4.6951 |
| A3d · Repeat | RTX 4000 Ada | 5.8516 | 5.3132 | 5.0032 | 4.7972 | 4.6945 |

I stopped A3b at update 820. Switching from my depthwise convolution to FLA's implementation raised throughput from 9,374 to 17,382 tokens/s on the A5000. The gate brought validation loss down another 0.015 at 17,324 tokens/s.

The hybrid led at update 200. Full attention led at every later evaluation. On the RTX 4000 Ada rerun, the gap narrowed from 0.0197 at update 400 to 0.0093 at update 1,000.

## Gated DeltaNet speed tests

I changed one FLA 0.6.2 setting at a time on the RTX 4000 Ada. I took the median throughput over updates 21–100, counting each update once. The original run first validated at update 200, so this table compares training loss.

| Setting | Tokens/s | Peak allocated GiB | Training loss at 100 |
| --- | ---: | ---: | ---: |
| A3d | 18,138 | 14.65 | 6.4341 |
| Save intermediates for backward | 18,621 | 15.21 | 6.4308 |
| Compute gate and sigmoid in FLA | 18,203 | 14.66 | 6.4295 |

I kept `disable_recompute=True`. The run used another 0.56 GiB and gained 2.7% in throughput. Moving the gate and sigmoid into FLA gained only 0.35% in one run. I kept the original gate computation. Both changes stayed within the 0.03 training loss tolerance at every update. The largest absolute differences from A3d were 0.0170 and 0.0247, respectively.

## What to measure next

The 24k tokens/s result comes from the earlier S3b model. I still need to time A1 and A3d back to back on the same GPU. For longer contexts, I want to measure time to a fixed validation loss, recall quality and memory per generated token. That last test requires carrying the recurrent state and convolution history between decoding steps. I haven't measured cache savings yet.

Before the planned 5B-token run, I also need to test a second seed, verify checkpoint continuation and prepare more data. The current training file contains about 50M tokens.

## References

- [nanochat experiments](https://github.com/karpathy/nanochat/blob/master/dev/LOG.md)
- [Muon](https://kellerjordan.github.io/posts/muon/)
- [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt)
