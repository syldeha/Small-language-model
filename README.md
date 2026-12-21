# Small Language Model

A **282.9M-parameter causal Transformer** built in PyTorch for training from random initialization, with a planned **5B-token pretraining budget**.

**Current stage — GPU sanity experiments.** Initial FP32 and BF16 mixed-precision runs have completed on an NVIDIA RTX 4000 Ada.

[Configuration](configs/training_config.yaml) · [Pretraining checklist](PRETRAINING_CHECKLIST.md)

**Architecture**

| Component | Configuration |
| --- | --- |
| Architecture | Decoder-only causal Transformer |
| Transformer blocks | 16 |
| Model width | 1,024 |
| Feed-forward hidden width | 2,048 |
| Attention | Grouped-query attention, 16 query heads and 8 key/value heads |
| Head dimension | 64 |
| Normalization | Pre-RMSNorm, Q/K RMSNorm, and a final RMSNorm |
| RMSNorm epsilon | `1e-6` |
| Position encoding | Rotary position embeddings, base `1,000,000` |
| Feed-forward activation | SwiGLU |
| Vocabulary | 64,400 token IDs from the LiquidAI LFM2.5-350M-Base tokenizer |
| Embedding and output head | Separate learned matrices |
| Linear biases / dropout | 0 / 0 |
| Current smoke-run context | 512 tokens |
| Stored parameter precision | FP32 |

![Qwen-style Transformer architecture with 16 blocks, grouped-query attention, and SwiGLU](images/Architecture.png)

*The image illustrates the initial 128-token configuration. The latest smoke runs use a 512-token context with the same model dimensions.*

**Initialization**

- Linear and embedding weights use Gaussian initialization with mean `0` and standard deviation `0.02`.
- Attention output projections use `0.02 / sqrt(2 * n_layers)`, approximately `0.003536` for 16 layers.
- RMSNorm scales start at `1`, with normalization calculations in FP32.

**Parameter allocation**

| Parameter group | Parameters | Share of total |
| --- | ---: | ---: |
| Input token embedding | 65,945,600 | 23.31% |
| Output projection | 65,945,600 | 23.31% |
| Transformer blocks and final RMSNorm | 151,030,784 | 53.38% |
| **Total** | **282,921,984** | **100%** |

**Tokenization uses the original LiquidAI LFM2.5-350M-Base tokenizer assets.**

- Original BPE tokenizer assets are stored locally. [Tokenizer assets](tokenizer_liquid/) · [Upstream tokenizer](https://huggingface.co/LiquidAI/LFM2.5-350M-Base/tree/main)
- Preprocessing stores token IDs as `uint16` and converts training batches to `torch.int64`.
- Raw corpus encoding uses `add_bos=False`, and `encode_document()` appends `<|endoftext|>` with ID `2`. [Tokenizer wrapper](model/tokenizer.py)

**Pretraining budget**

| Planning statistic | Value |
| --- | ---: |
| Model parameters | 282.9M |
| Planned training-token budget | 5B |
| Planned tokens per model parameter | Approximately 17 |

**Training plan**

1. **Small GPU sanity run.** Compare FP32 and BF16 mixed-precision training, checking loss, gradients, numerical stability, throughput, and memory. *Completed, see the results below.*
2. **Fixed evaluation.** Freeze held-out documents and scoring settings, then verify repeatable validation loss and perplexity.
3. **Checkpoint continuation.** Compare uninterrupted and resumed training with optimizer, scheduler, random, data-position, and progress states restored.
4. **WSD experiment.** Test MiniCPM's Warmup Stable Decay approach, validating warmup, a stable learning rate, a full checkpoint before decay, and separate continuation and decay branches.
5. **5B-token pretraining.** Train on the prepared corpus after completing the validation checks, with periodic evaluation and recoverable checkpoints.

Detailed acceptance checks are maintained in the [pretraining checklist](PRETRAINING_CHECKLIST.md).

**Step 1 results: 4× faster training, same learning**

The same model was trained in FP32 and in BF16 mixed precision on one RTX 4000 Ada (20 GB). The losses stayed almost identical (5.441 and 5.439 on validation after 400 updates), so BF16 was kept. The speedups were then added one at a time:

| Version | Tokens/s | vs FP32 | Peak memory | Val. loss at update 100 |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 6,001 | 1.0× | 7.8 GiB | 6.670 |
| + BF16 mixed precision | 14,769 | 2.5× | 7.3 GiB | 6.671 |
| + Causal attention without a mask | 15,516 | 2.6× | 7.3 GiB | 6.667 |
| + `torch.compile` | 19,190 | 3.2× | 6.4 GiB | 6.662 |
| + Larger micro-batch (4 → 16) | 22,502 | 3.7× | 13.4 GiB | 6.670 |
| + Compiled Muon and fused AdamW | **24,075** | **4.0×** | 13.4 GiB | 6.666 |

Every version uses 16,384 tokens per update. A full run of 1,000 updates confirmed the result: the final validation loss is 4.737 with all the speedups, against 4.735 for the first BF16 version, and a loss of 4.85 takes about 9 minutes of training instead of about 15.

Chunked cross-entropy and an FP8 output layer were also tested, but both were slower. Full log: [EXPERIMENTS.md](EXPERIMENTS.md).

**References**

- MiniCPM — Warmup Stable Decay learning-rate scheduling. [Paper](https://arxiv.org/abs/2404.06395)
- Andrej Karpathy — nanoGPT implementation and training workflow. [Repository](https://github.com/karpathy/nanoGPT)
- Sebastian Raschka — LLM architecture explanations and implementations. [Website](https://sebastianraschka.com/)
