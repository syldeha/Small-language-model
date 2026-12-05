# Pretraining checklist

Set up the metrics first, then complete the four checks on the RTX 4000 before scaling.

## Set up the metrics

Start with loss, learning rates, and counters. Add gradient and numerical checks, then record throughput and GPU memory. Log validation loss and perplexity at each fixed validation run.

| Metric | What to record |
| --- | --- |
| Training loss | Cross-entropy in nats per scored token |
| Validation loss | Cross-entropy on the fixed held-out set, averaged over scored tokens |
| Perplexity | `exp(validation_loss)` |
| Learning rate | The rate applied to each optimizer group at the update |
| Global gradient norm before clipping | Measure after accumulation and after unscaling when using a gradient scaler |
| Clipping frequency | Fraction of eligible updates whose gradients were clipped |
| NaN/Inf events and skipped updates | Record each event and the update where it happened |
| Tokens processed and optimizer updates | Record processed tokens, scored tokens, and successful logical updates |
| Global tokens per update | Record the effective batch across all ranks and accumulated micro-batches |
| Throughput | Tokens per second and seconds per update |
| Peak GPU memory | Record peak allocated and reserved memory over the measured interval |

A logical update is one coordinated AdamW and Muon update after accumulation. For padded or masked batches, track processed positions and the targets included in the loss separately. Compare trends across runs that use the same tokenizer, validation examples, and scoring settings.

Inspect these periodically:

- **Fixed-prompt generations.** Save the prompt, output, checkpoint, and decoding settings. Look for changes in coherence, repetition, or collapse.
- **Data loading time.** Measure how long training waits for the next batch.

## Checks before scaling

1. [ ] **Compare FP32 and BF16 mixed precision.** First verify that targets shift by one token, changing future tokens leaves earlier logits unchanged, and the model can overfit one tiny fixed batch. Then start both runs from identical FP32 parameters and use the same batches and schedule. Compare losses, gradients, and updates through warmup and several updates at peak learning rate. Check for NaN, Inf, and skipped updates. Record the observed differences and the tolerances used.
2. [ ] **Fix the validation set.** Hold out documents before tokenization. Save the validation examples or window offsets and the scoring rules. Reuse them for every run. Verify that evaluating the same checkpoint twice gives the same loss and perplexity within a recorded tolerance.
3. [ ] **Compare uninterrupted and resumed training.** Save after a completed update. Resume in a fresh process with both optimizer and scheduler states, RNG state, data position, and token and update counters restored. Compare the next batches, learning rates, losses, and parameter updates with an uninterrupted run.
4. [ ] **Test Warmup Stable Decay for extendable pretraining.** Warm up, hold each optimizer at its peak learning rate, and save a full checkpoint before decay. Resume once at the plateau rates and once in a separate run with a short decay. Verify that the continuation preserves progress and that the decay reaches its configured endpoint. Keep the pre-decay checkpoint for future training. [MiniCPM, §4](https://arxiv.org/html/2404.06395#S4)
