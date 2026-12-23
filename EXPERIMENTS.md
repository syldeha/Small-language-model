# Training speed experiments

Goal: reach the same validation loss in less GPU time, on one RTX 4000 Ada (20 GB).

Model: 283M parameters, 16 layers, width 1024, context 512, FineWeb-Edu data.

There are two ways to win, and each has its own test:

- **Speed:** more tokens per second, with the same loss at every update.
- **Learning:** a lower loss for the same number of tokens.

## Rules

1. Change **one thing** per experiment, and commit before each run.
2. Check that the GPU is free first with `nvidia-smi`. This machine is shared, and another job makes the timings meaningless.
3. Always start from scratch (`load_checkpoint: null`) with seed 2000.
4. Give each experiment its own `default_root_dir`, for example `./checkpoints_medium/exp_S1/`.
5. Keep the change if it wins. It then becomes part of the next baseline.
6. Write down failures too.

## Baseline (B0)

`pretest_bf16/metrics/version_1`, BF16, micro-batch 4 × 8 accumulation steps = 16,384 tokens per update.

| Measure | Value |
|---|---|
| Median speed | 14,781 tokens/s |
| Time per update | 1.11 s |
| Peak memory | 7.3 GiB |
| Skipped updates | 0 |

| Update | 100 | 200 | 400 | 600 | 800 | 1000 |
|---|---|---|---|---|---|---|
| Validation loss | 6.6706 | 6.1019 | 5.4390 | 5.0775 | 4.8465 | 4.7350 |

**Target: validation loss 4.85.** B0 gets there at update 800: 13.1M tokens, about 14.8 minutes of training time (validation and checkpoints not included).

## The two tests

### Test A: speed (about 2 minutes)

- Set `max_steps: 200` (100 updates). Leave `total_steps: 1000`, so the learning rates match B0.
- Turn checkpoints off (see P1).
- Compare the median of `perf/tokens_per_second` after update 20.
- **Pass:** faster than the baseline, and each training loss within 0.03 of B0 at the same update. BF16 and FP32 differed by at most 0.017, so a larger gap suggests a bug.

### Test B: learning (about 20 minutes)

- Full run: `max_steps: 2000` (1000 updates), `total_steps: 1000`.
- Compare the validation loss at update 1000, and the time to reach 4.85.
- **Pass:** better than the baseline by more than the seed noise measured in P3.

## Task list

### Preparation

- [x] **P1. Make checkpoints optional.** `training.py:78` always passes `checkpoint_callback`. Lightning raises an error if `enable_checkpointing` is `false` while that callback is present, so add it only when checkpoints are enabled. This also saves disk quota.
- [ ] **P2. Fix resuming.** A resumed run replays the first batches, because the random state used at `data/dataset.py:20` isn't saved. Save and restore it, along with `token_seen` and `logical_updates`. Hint: give the dataset its own `torch.Generator`, and look at `on_save_checkpoint` and `on_load_checkpoint` in Lightning. *Not needed for the short tests, but required before the long run.*
- [ ] **P3. Measure the seed noise.** Run B0 again with another seed (Test B). The difference in final validation loss is the smallest gain we can trust.
- [x] **P4. Measure the GPU's real peak.** Measured on 2026-12-20: 70 to 74 TFLOPS in BF16 and 16 in FP32, at the 130 W power limit. The model needs about 1.4 GFLOP per token, so B0 uses about 29% of the BF16 peak and S2 about 37%.

### Part 1: speed (Test A)

- [x] **S1. Let attention use its fastest kernel.** `model/attention.py:248` passes an explicit mask, which prevents PyTorch from using FlashAttention. Use `attn_mask=None` and `is_causal=True` when there is no cache. The mask built at `model/Qwen3.py:77` then isn't needed in training. *Check that changing a future token leaves earlier logits unchanged.*
- [x] **S2. Compile the model.** After `model/qwen3Module.py:18`, call `self.model.compile()`. Prefer it to `self.model = torch.compile(...)`, which adds a prefix to the checkpoint names. The first updates will be slow. Text generation (`qwen3Module.py:216`) uses changing lengths and may trigger recompiling, so watch the time after each validation.
- [x] **S3. Faster optimizers.** Add `fused=True` to AdamW (`qwen3Module.py:288`), then test `compile_backend=True` in Muon (`qwen3Module.py:278`). Measure them separately.
- [x] **S4. Bigger micro-batches.** Try 8 × 4, then 16 × 2, which keeps 16,384 tokens per update. `val_check_interval` counts micro-batches, so use 400, then 200, to keep validating every 100 updates. Watch peak memory.
- [ ] **S5. Built-in RMSNorm.** `model/FFN.py:19-22` converts to FP32 and back at every norm. Try `torch.nn.functional.rms_norm`. With S2 active, the gain may be small.
- [ ] **S6. Rounder vocabulary size.** 64,400 isn't a multiple of 64. Try 64,448 (`training_config.yaml:14`). This changes the initial weights, so the losses won't match B0 exactly. Confirm with Test B.
- [ ] **S7. Less measuring.** `qwen3Module.py:142` waits for the GPU at every update, because `_performance_window` is 1 (line 126). Try 20. I expect little gain, since one update takes over a second.
- [x] **S8. Chunked loss.** Compute the output layer and the loss 1,024 tokens at a time with `chunked_cross_entropy` (`model/utils.py`), so the full logits table is never stored. It saves memory but computes the output layer twice, about 9% more calculation. Test S8a at 16 × 2 to measure the memory saved and the speed lost, then S8b at 32 × 1 to see whether the freed memory pays off.

### Part 2: learning (Test B)

- [ ] **L1. Tune the learning rates.** Muon and AdamW both use 0.0006, but they work differently and probably need different values. Try Muon at half and double, then AdamW. Change both `lr` and keep the schedule shape. This is probably the biggest win in this part.
- [ ] **L2. Start the output layers at zero.** The zero init at `model/attention.py:204` is overwritten by `model/Qwen3.py:41-47`. Make it effective for `out_proj`, and try it for `fc3` in `model/FFN.py`.
- [ ] **L3. Learning-rate schedule.** Compare cosine with warmup, constant, then decay (WSD). With WSD, training can be extended from the checkpoint saved before the decay.
- [ ] **L4. Tokens per update.** Try 8,192 and 32,768 at equal total tokens. The learning rate may need adjusting.
- [x] **L5. ReLU² instead of SwiGLU.** At `model/FFN.py:42`, replace the gated pair (`fc1`, `fc2`) with one layer followed by `relu(x)**2`, then `fc3`. Use `hidden_dim: 3072` to keep the same number of parameters. nanochat found SwiGLU worse on steps, time and compute.
- [x] **L6. Token embedding shortcut to every layer.** Before each block, add back the normalized token embedding times a learnable number (`x0_scale`, one per layer, starting at 0), in `model/Qwen3.py`. Give it its own AdamW group with a learning rate of 0.2. Measured on the BF16 checkpoint: the embedding has a size of 0.023, against 11.6 after layer 1 and 76.6 after layer 16. nanochat: 0.0057 bits per byte better at 16 layers. (This replaces the earlier note about scaling the residual itself, which only added a small extra gain there.)
- [x] **L7. Cautious weight decay.** At `model/muon.py:110`, shrink a weight only where the update also moves it towards zero (`p * g > 0`). nanochat calls it a solid improvement.
- [ ] **L8. Value embeddings.** Add a second token embedding to the attention values (`model/attention.py:217`) in some layers. Put `tok_emb` in its name so that AdamW trains it. It adds parameters, so compare by time to the target loss.
- [ ] **L9. Better data (ClimbMix).** nanochat's biggest gain: 27% less time than with FineWeb-Edu. Score it on the current `val.bin`, or the losses can't be compared. Non-commercial license, and it needs disk space.

### Part 3: bigger ideas (after parts 1 and 2)

- [ ] **X1. N-gram memory (Engram).** Add a lookup table of 2- and 3-token patterns to two layers. Train the table with AdamW, not Muon. Compare with a plain model of equal parameter count.
- [x] **X2. FP8 output layer: ruled out for now.** Timed on 2026-12-20 for 8,192 tokens, forward and backward: 48 ms in BF16, 73 ms in FP8 including conversions (simple version, not compiled). Other layers weren't tested.


## Results

| ID | Date | Commit | Change | Tokens/s | vs baseline | Peak GiB | Val loss (update) | Time to 4.85 | Keep? |
|---|---|---|---|---|---|---|---|---|---|
| B0 | 2026-12-19 | | BF16 baseline | 14,781 | 1.00× | 7.3 | 4.7350 (1000) | 14.8 min | yes |
| S1a | 2026-12-20 | | `is_causal=True`, mask still passed | 15,109 | 1.02× | 7.3 | 6.6746 (100) | | replaced by S1 |
| S1 | 2026-12-20 | | `is_causal=True`, no mask | 15,516 | 1.05× | 7.3 | 6.6670 (100) | | yes |
| S2 | 2026-12-20 | | S1 + `self.model.compile()` | 19,190 | 1.30× | 6.4 | 6.6622 (100) | | yes |
| S4 (invalid) | 2026-12-20 | | S2 with micro-batch 4 × 4 by mistake: 8,192 tokens per update | 16,628 | 1.13× | 6.4 | 6.8933 (100) | | no, rerun with 8 × 4 |
| S4 (shared GPU) | 2026-12-20 | | S2 + micro-batch 8 × 4 | 15,449 (not valid: another job on the GPU) | – | 8.7 | 6.6718 (100) | | loss passes, rerun for speed |
| S4 | 2026-12-20 | | S2 + micro-batch 8 × 4 | 21,751 | 1.47× | 8.7 | 6.6764 (100) | | yes |
| S4b | 2026-12-20 | | S2 + micro-batch 16 × 2 (`exp_s4/version_4`) | 22,502 | 1.52× | 13.4 | 6.6698 (100) | | yes |
| S8b | 2026-12-20 | | Chunked loss (1,024 tokens) + 32 × 1 (`exp_s5/version_0`) | 17,579 | 1.19× | 12.9 | no validation | | no, 22% slower than S4b |
| S3a | 2026-12-20 | | S4b + `compile_backend=True` in Muon | 23,493 | 1.59× | 13.4 | 6.6589 (100) | | yes |
| S3b | 2026-12-20 | | S3a + `fused=True` in AdamW (`exp_s3b/version_1`) | 24,075 | 1.63× | 13.4 | 6.6661 (100) | | yes |
| B1 | 2026-12-20 | 31fe609 | Test B: full run with S1 to S3b (`expB1/version_0`) | 23,790 | 1.61× | 13.4 | 4.7366 (1000) | 9.2 min | **new baseline** |
| L1a | 2026-12-21 | 49ab550 | Muon learning rate 0.0012 (`exp_L1a/version_0`, shared RTX 3090) | not comparable | – | 13.4 | 4.7537 (1000) | | no, 0.017 worse than B1 |
| L5 | 2026-12-21 | 49ab550 + edits | ReLU² with `hidden_dim` 3072 (`exp_L5_relu2/version_0`, shared RTX 3090) | not comparable | – | 13.4 | 4.7296 (1000) | | tie: 0.007 better than B1, lead shrinking from 0.050 at update 200 |
| L6 | 2026-12-23 | 1b643de + edits | Token embedding shortcut, `x0_scale` with AdamW lr 0.02 (`exp_L6_x0_scale/version_0`, RTX 3090 alone) | 20957 (RTX 3090) | – | 13.4 | 4.6796 (1000) | update 733 vs 798 | **yes, 0.057 better than B1** |
| L6+L5 | 2026-12-23 | e0f02df + edits | Shortcut + ReLU² (`exp_L6_relu_2/version_0`, RTX 3090 alone) | 21252 (L6: 20954) | 1.01× vs L6 | 13.4 | 4.6759 (1000) | | tie: 0.004 better than L6 |
| L7 | 2026-12-23 | 554f768 + edits | Cautious weight decay in Muon (`exp_L7_weight_decay/version_0`) | shared GPU | – | 13.4 | 4.6776 (1000) | | tie: weight decay too weak to matter in 1000 updates; retest in a longer run |

## Before the long run

- Resuming is fixed and tested (P2).
- `total_steps` equals `max_steps / 2`. Otherwise the learning rate climbs again after the end.
- **More data.** `train.bin` has about 50M tokens. nanochat found about 10.5 tokens per parameter best for its models, which would be about 3B tokens here (6 GB as `uint16`). The older rule of 20 gives 5.7B tokens (11 GB). Neither fits in the free quota, so we need a storage plan.
- **Time.** At the S3b speed (24,075 tokens/s), 3B tokens take about 34 hours and 5.7B about 66 hours.

## Reading

- [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt): a speedrun where each record shows what one technique gained.
- [Muon](https://kellerjordan.github.io/posts/muon/): how the optimizer works.
- [Engram](https://arxiv.org/abs/2601.07372): the n-gram memory paper.
- [nanochat experiment log](https://github.com/karpathy/nanochat/blob/master/dev/LOG.md): what worked and what failed on small models. Source of L5 to L9.
