---
doc_id: INT-mlc-ai-coding
title: AI Coding :robot:
doc_type: interview
source: Machine-Learning-Interviews (alirezadir)
license: MIT
url: https://github.com/alirezadir/Machine-Learning-Interviews/blob/HEAD/src/MLC/ai-coding.md
topic: MLC
competencies: transformers-llms
---
#  AI Coding :robot:

AI coding interviews now span language-model internals, generative-AI building blocks, agent control loops, and a smaller set of classic machine-learning implementations. This chapter keeps all of them in one catalog.

The question bank has 132 questions. The 51 with a link in the **Answer** column have a tested reference implementation. Start with those, then use the rest for timed practice.

## Contents

- How to use this chapter
- Question bank: LLMs and inference · Generative AI · Agentic AI · AI engineering and PyTorch · Classic ML
- PyTorch mock interview
- What to explain during the interview
- Evidence and tag policy

## How to use this chapter

1. Restate the input, output, shapes, assumptions, and failure behavior.
2. Implement a correct baseline without opening the answer.
3. Test a normal case and at least one boundary or failure case.
4. Compare with the linked answer, then explain complexity and production trade-offs.
5. Target 15 minutes for **Easy**, 20–35 minutes for **Medium**, and 40–60+ minutes for **Hard** questions.

Run the Python answer tests from the repository root:

```bash
uv run --with numpy --with torch python -m unittest discover -s src/MLC/tests -p "test_*.py"
```

Without `--with torch`, the PyTorch answer tests are skipped and the NumPy answers still run.

Before coding an LLM or post-training question, read the matching topic page. Each one explains the algorithm and lists what you should be able to write.

Difficulty colors:   

## Question bank

IDs are stable, and new questions continue each track's sequence. Framework-neutral wording is preferred; the `pytorch` tag marks questions where tensor or autograd details are the point. The **Evidence** column says where a matching task appears publicly; see the evidence policy.

### LLMs and inference

Tokenization, attention, batching, decoding, and inference state.

| ID | Question | Difficulty | Tags | Evidence | Answer |
| --- | --- | --- | --- | --- | --- |
| AIC-LLM-001 | Implement TF-IDF for a query and corpus. |  | `nlp`, `retrieval` | [DML #60](https://www.deep-ml.com/problems/60) | Python |
| AIC-LLM-002 | Implement scaled dot-product attention with stable softmax and masks. |  | `attention`, `modern-architectures` | [DML #53](https://www.deep-ml.com/problems/53), IR-Attention | Python |
| AIC-LLM-003 | Learn BPE merges and encode unseen words deterministically. |  | `tokenization`, `llm-foundations` | TL, [DML #380](https://www.deep-ml.com/problems/380) | Python |
| AIC-LLM-004 | Construct causal and padding masks with explicit Boolean semantics. |  | `attention`, `masking` | TL, IR-Attention | Python |
| AIC-LLM-005 | Implement sinusoidal positional encodings, including odd widths. |  | `position`, `modern-architectures` | TL | Python |
| AIC-LLM-006 | Implement temperature, top-k, and top-p sampling. |  | `llm-decoding`, `probability` | TL | Python |
| AIC-LLM-007 | Implement an append-only KV cache for prefill and decode. |  | `llm-inference`, `attention` | TL, [DML #376](https://www.deep-ml.com/problems/376) | Python |
| AIC-LLM-008 | Pad variable-length token sequences and return a validity mask. |  | `batching`, `masking`, `pytorch` | TL/PyTorch pattern | Python |
| AIC-LLM-009 | Implement multi-head attention and preserve all head/batch dimensions. |  | `attention`, `modern-architectures`, `pytorch` | TL, IR-Attention | PyTorch |
| AIC-LLM-010 | Implement grouped-query attention and explain KV-memory savings. |  | `attention`, `llm-inference` | TL | PyTorch |
| AIC-LLM-011 | Implement RMS normalization and compare it with LayerNorm. |  | `normalization`, `llm-foundations` | TL | PyTorch |
| AIC-LLM-012 | Implement rotary positional embeddings for batched Q/K tensors. |  | `position`, `modern-architectures` | TL | PyTorch |
| AIC-LLM-013 | Implement beam search with length normalization and completed beams. |  | `llm-decoding`, `search` | TL | PyTorch |
| AIC-LLM-014 | Implement sliding-window attention and verify its receptive field. |  | `attention`, `modern-architectures` | TL |  |
| AIC-LLM-015 | Implement speculative decoding with an exact acceptance rule. |  | `llm-inference`, `decoding` | TL | PyTorch |
| AIC-LLM-016 | Design the scheduler state for continuous batching. |  | `llm-inference`, `systems` | TL |  |
| AIC-LLM-017 | Implement a sparse mixture-of-experts router with capacity limits. |  | `modern-architectures`, `routing` | TL, DML |  |
| AIC-LLM-018 | Add gradient checkpointing and verify gradient parity. |  | `alignment-training`, `memory` | TL |  |
| AIC-LLM-019 | Estimate model, KV-cache, and activation memory for inference. |  | `llm-inference`, `gpu-systems` | TL/DML pattern |  |
| AIC-LLM-020 | Implement a small transformer language-model forward pass. |  | `llm-foundations`, `pytorch` | TL | PyTorch |
| AIC-LLM-021 | Implement tiled attention with an online softmax, as in FlashAttention. |  | `attention`, `gpu-systems` | TL |  |
| AIC-LLM-022 | Implement ring attention by passing KV blocks between devices. |  | `attention`, `gpu-systems`, `distributed` | TL |  |
| AIC-LLM-023 | Write a fused row-wise softmax kernel in Triton and benchmark it. |  | `gpu-systems`, `performance` | TL |  |
| AIC-LLM-024 | Implement a selective state-space (Mamba-style) scan. |  | `modern-architectures`, `sequence-models` | TL |  |
| AIC-LLM-025 | Build a minimal inference engine with prefill, decode, and a KV cache. |  | `llm-inference`, `systems` | TL |  |
| AIC-LLM-026 | Extract sentence embeddings from a decoder LLM and compare pooling strategies. |  | `embeddings`, `retrieval`, `pytorch` | TL |  |
| AIC-LLM-027 | Implement 2D positional embeddings for image patches. |  | `position`, `vision`, `modern-architectures` | TL |  |

### Generative AI

Adaptation, alignment, retrieval, multimodal learning, and diffusion.

| ID | Question | Difficulty | Tags | Evidence | Answer |
| --- | --- | --- | --- | --- | --- |
| AIC-GEN-001 | Implement the LoRA update for a linear layer. |  | `alignment-training`, `low-rank` | TL, [DML #222](https://www.deep-ml.com/problems/222) | Python |
| AIC-GEN-002 | Implement symmetric contrastive loss with in-batch negatives. |  | `modern-architectures`, `InfoNCE` | TL, [DML #384](https://www.deep-ml.com/problems/384) | Python |
| AIC-GEN-003 | Implement exact cosine top-k retrieval for a small RAG corpus. |  | `retrieval`, `embeddings` | TL retrieval pattern | Python |
| AIC-GEN-004 | Implement DPO loss from policy and reference log probabilities. |  | `alignment-training`, `preference-learning` | TL | Python |
| AIC-GEN-005 | Combine conditional and unconditional predictions for classifier-free guidance. |  | `modern-architectures`, `diffusion` | TL, [DML #397](https://www.deep-ml.com/problems/397) | Python |
| AIC-GEN-006 | Implement DDPM forward noising and one reverse denoising step. |  | `modern-architectures`, `diffusion` | TL |  |
| AIC-GEN-007 | Implement DDIM sampling and explain the determinism trade-off. |  | `modern-architectures`, `diffusion` | TL |  |
| AIC-GEN-008 | Implement a knowledge-distillation loss with temperature scaling. |  | `modern-architectures`, `distillation` | TL |  |
| AIC-GEN-009 | Implement PPO's clipped objective for an RLHF minibatch. |  | `alignment-training`, `preference-learning` | TL | PyTorch |
| AIC-GEN-010 | Implement a GRPO-style grouped advantage calculation. |  | `alignment-training`, `preference-learning` | TL | PyTorch |
| AIC-GEN-011 | Implement a supervised fine-tuning batch with response-only loss masking. |  | `alignment-training`, `masking` | TL pattern | PyTorch |
| AIC-GEN-012 | Implement a ViT patch embedding and masked-autoencoder masking step. |  | `modern-architectures`, `vision` | TL |  |

### Agentic AI

The deterministic code around a model: schemas, tool dispatch, budgets, retries, state, and termination.

| ID | Question | Difficulty | Tags | Evidence | Answer |
| --- | --- | --- | --- | --- | --- |
| AIC-AGT-001 | Validate model-produced JSON arguments against a tool schema. |  | `agentic-ai`, `tools`, `schema` | IR-Agent | Python |
| AIC-AGT-002 | Build a tool registry that checks names, signatures, and permissions. |  | `agentic-ai`, `tools`, `permissions` | IR-Agent | Python |
| AIC-AGT-003 | Separate planner output from executor state and trace each step. |  | `agentic-ai`, `orchestration`, `tracing` | IR-Agent pattern | Python |
| AIC-AGT-004 | Retry a transient tool failure without duplicating side effects. |  | `agentic-ai`, `reliability`, `idempotency` | IR-Agent pattern | Python |
| AIC-AGT-005 | Enforce a token budget while preserving pinned instructions and recent turns. |  | `agentic-ai`, `memory`, `token-budget` | IR-Agent pattern | Python |
| AIC-AGT-006 | Implement a bounded model/tool loop that returns a final answer or typed stop reason. |  | `agentic-ai`, `tools`, `termination` | IR-Agent | Python |
| AIC-AGT-007 | Extend a single-tool agent to handle multiple sequential tool calls. |  | `agentic-ai`, `tools`, `orchestration` | IR-Agent |  |
| AIC-AGT-008 | Detect repeated identical tool calls and terminate an unproductive loop. |  | `agentic-ai`, `termination`, `reliability` | IR-Agent pattern |  |
| AIC-AGT-009 | Record an agent trace that separates model proposals, approvals, calls, and results. |  | `agentic-ai`, `observability`, `tools` | IR-Agent pattern |  |
| AIC-AGT-010 | Test an agent loop with a scripted fake model and deterministic tool failures. |  | `agentic-ai`, `testing`, `reliability` | IR-Agent pattern |  |

### AI engineering and PyTorch

Framework fluency: tensors, training loops, debugging, and performance. The PyTorch mock interview works through several of these with full answers.

#### Tensors, data loading, and preprocessing

| ID | Question | Difficulty | Tags | Evidence | Answer |
| --- | --- | --- | --- | --- | --- |
| AIC-ENG-001 | Normalize tensor rows without loops while preserving dtype and device. |  | `pytorch`, `tensor-operations` | TL/PyTorch pattern |  |
| AIC-ENG-002 | Implement a custom Dataset and DataLoader for structured records. |  | `pytorch`, `data-loading` | TL |  |
| AIC-ENG-003 | Write a collator for variable-length examples and masks. |  | `pytorch`, `batching` | TL/PyTorch pattern |  |
| AIC-ENG-016 | Split a sequence into batches with an explicit final-batch policy. |  | `python`, `batching` | DML/PyTorch pattern |  |
| AIC-ENG-017 | Stream and transform records lazily from a dataset larger than memory. |  | `python`, `data-loading` | DML/PyTorch pattern |  |
| AIC-ENG-018 | Flatten and reconstruct a nested model configuration without key collisions. |  | `python`, `configuration` | PyTorch practice pattern |  |
| AIC-ENG-020 | Build a safe registry for losses, optimizers, and preprocessing functions. |  | `python`, `configuration`, `pytorch` | TL/PyTorch pattern |  |
| AIC-ENG-022 | Accept NumPy arrays or tensors under one explicit conversion and return contract. |  | `numpy`, `pytorch`, `api-design` | DML/PyTorch pattern |  |
| AIC-ENG-023 | Compute a masked mean for `[B, T, D]` values and a `[B, T]` mask. |  | `pytorch`, `tensor-operations`, `masking` | DML/PyTorch pattern |  |
| AIC-ENG-024 | Compute pairwise cosine similarity for two embedding matrices. |  | `pytorch`, `embeddings`, `retrieval` | TL retrieval pattern |  |
| AIC-ENG-025 | Compute top-k correctness without a loop over examples. |  | `pytorch`, `evaluation`, `tensor-operations` | DML/PyTorch pattern |  |
| AIC-ENG-026 | Implement one-hot encoding with validated label ranges. |  | `pytorch`, `tensor-operations` | DML/PyTorch pattern |  |
| AIC-ENG-027 | Build label-smoothed targets and state the smoothing convention. |  | `pytorch`, `losses` | DML/PyTorch pattern |  |
| AIC-ENG-029 | Gather one class score per example from a `[B, C]` tensor. |  | `pytorch`, `tensor-operations` | TL/PyTorch pattern |  |
| AIC-ENG-030 | Fix a noncontiguous-tensor failure involving `view`, `reshape`, and strides. |  | `pytorch`, `tensor-operations`, `debugging` | TL/PyTorch pattern |  |
| AIC-ENG-032 | Demonstrate the storage and graph differences among `detach`, `clone`, and `no_grad`. |  | `pytorch`, `autograd` | TL/PyTorch pattern |  |
| AIC-ENG-033 | Implement fitted `transform` and `inverse_transform` standardization with saved state. |  | `pytorch`, `data-preprocessing` | DML, IR-PyTorch pattern |  |
| AIC-ENG-034 | Normalize image batches with per-channel statistics and explicit range assumptions. |  | `pytorch`, `computer-vision`, `data-preprocessing` | TL |  |
| AIC-ENG-035 | Fit imputation state without validation or inference leakage. |  | `data-preprocessing`, `leakage` | DML, IR-PyTorch pattern |  |
| AIC-ENG-036 | Handle unseen categories at inference without changing the trained vocabulary. |  | `data-preprocessing`, `categorical-data` | DML preprocessing pattern |  |
| AIC-ENG-037 | Seed stochastic augmentation correctly across DataLoader workers and epochs. |  | `pytorch`, `data-loading`, `reproducibility` | TL/PyTorch pattern |  |
| AIC-ENG-045 | Move a nested batch to a device while preserving non-tensor metadata. |  | `pytorch`, `tensor-operations` | TL/PyTorch pattern |  |

#### Models, training loops, and checkpointing

| ID | Question | Difficulty | Tags | Evidence | Answer |
| --- | --- | --- | --- | --- | --- |
| AIC-ENG-004 | Implement a complete training epoch with correct gradient handling. |  | `pytorch`, `training` | TL, IR-PyTorch |  |
| AIC-ENG-005 | Implement evaluation with correct mode, inference context, and weighted loss. |  | `pytorch`, `evaluation` | TL, IR-PyTorch |  |
| AIC-ENG-006 | Add mixed precision and place gradient clipping in the correct order. |  | `pytorch`, `training`, `gpu-systems` | TL |  |
| AIC-ENG-007 | Save and restore model, optimizer, scheduler, scaler, and RNG state. |  | `pytorch`, `checkpointing`, `reproducibility` | TL |  |
| AIC-ENG-012 | Implement an RNN or LSTM from scratch and check hidden-state shapes. |  | `pytorch`, `sequence-models` | TL |  |
| AIC-ENG-013 | Implement a CNN and verify parameter initialization and output shapes. |  | `pytorch`, `computer-vision` | TL |  |
| AIC-ENG-014 | Freeze and unfreeze a pretrained backbone without stale optimizer groups. |  | `pytorch`, `fine-tuning` | TL/PyTorch pattern |  |
| AIC-ENG-019 | Merge metric dictionaries using sample-count weighting. |  | `evaluation`, `streaming` | DML evaluation pattern |  |
| AIC-ENG-021 | Make a stochastic utility reproducible without mutable global state. |  | `reproducibility`, `testing` | TL/PyTorch pattern |  |
| AIC-ENG-028 | Accumulate a multiclass confusion matrix without storing all predictions. |  | `pytorch`, `evaluation`, `streaming` | DML evaluation pattern |  |
| AIC-ENG-039 | Implement a streaming metric with `update`, `compute`, and `reset`. |  | `evaluation`, `streaming`, `pytorch` | DML evaluation pattern |  |
| AIC-ENG-040 | Implement early stopping with direction, minimum delta, patience, and checkpoint state. |  | `pytorch`, `training`, `checkpointing` | TL/PyTorch pattern |  |
| AIC-ENG-041 | Add gradient accumulation and handle the final partial accumulation group. |  | `pytorch`, `training`, `gpu-systems` | TL |  |
| AIC-ENG-042 | Place scheduler steps correctly for per-update, per-epoch, and plateau schedulers. |  | `pytorch`, `training`, `optimization` | TL/PyTorch pattern |  |
| AIC-ENG-044 | Keep one loop task-agnostic by injecting classification and regression adapters. |  | `pytorch`, `training`, `api-design` | PyTorch practice pattern |  |
| AIC-ENG-046 | Preserve stable sample identifiers and source order through distributed prediction. |  | `pytorch`, `evaluation`, `distributed` | PyTorch practice pattern |  |
| AIC-ENG-051 | Verify identical predictions after checkpoint restoration. |  | `pytorch`, `checkpointing`, `testing` | TL/PyTorch pattern |  |
| AIC-ENG-053 | Implement a feedforward network as both `Sequential` and a custom module. |  | `pytorch`, `deep-learning` | TL |  |
| AIC-ENG-054 | Train an autoencoder and choose a threshold for anomaly detection. |  | `pytorch`, `modern-architectures`, `evaluation` | TL |  |

#### Debugging and testing

| ID | Question | Difficulty | Tags | Evidence | Answer |
| --- | --- | --- | --- | --- | --- |
| AIC-ENG-008 | Implement a custom autograd function and validate it numerically. |  | `pytorch`, `autograd`, `testing` | TL |  |
| AIC-ENG-009 | Diagnose a broken pipeline spanning data, model, loss, and optimizer. |  | `pytorch`, `debugging`, `training` | IR-PyTorch |  |
| AIC-ENG-010 | Find a retained-computation-graph memory leak in a training loop. |  | `pytorch`, `debugging`, `memory` | IR-PyTorch pattern |  |
| AIC-ENG-015 | Verify that evaluation does not change parameters or BatchNorm buffers. |  | `pytorch`, `testing`, `evaluation` | IR-PyTorch pattern |  |
| AIC-ENG-031 | Explain and fix an in-place operation that breaks autograd. |  | `pytorch`, `autograd`, `debugging` | TL |  |
| AIC-ENG-043 | Detect a non-finite loss and coordinate the recovery decision across workers. |  | `pytorch`, `training`, `reliability` | IR-PyTorch pattern |  |
| AIC-ENG-047 | Use a tiny dataset to test whether a model can deliberately overfit. |  | `pytorch`, `testing`, `debugging` | IR-PyTorch pattern |  |
| AIC-ENG-048 | Diagnose a training loss that never changes. |  | `pytorch`, `debugging`, `training` | IR-PyTorch |  |
| AIC-ENG-049 | Diagnose validation outputs that change across identical runs. |  | `pytorch`, `debugging`, `reproducibility` | IR-PyTorch pattern |  |
| AIC-ENG-050 | Numerically check analytical or autograd gradients. |  | `pytorch`, `autograd`, `testing` | TL |  |
| AIC-ENG-052 | Implement and test a custom activation and a custom Huber loss. |  | `pytorch`, `autograd`, `losses` | TL |  |
| AIC-ENG-060 | Refactor a monolithic training script into testable data, model, loop, metric, and checkpoint modules. |  | `pytorch`, `software-engineering`, `testing` | IR-PyTorch pattern |  |

#### Performance, distributed training, and deployment

| ID | Question | Difficulty | Tags | Evidence | Answer |
| --- | --- | --- | --- | --- | --- |
| AIC-ENG-011 | Benchmark a tensor operation without introducing accidental synchronization. |  | `pytorch`, `performance`, `gpu-systems` | TL |  |
| AIC-ENG-038 | Profile why additional DataLoader workers can reduce throughput. |  | `pytorch`, `data-loading`, `performance` | TL/PyTorch pattern |  |
| AIC-ENG-055 | Quantize a small language model and measure quality, memory, and latency changes. |  | `pytorch`, `llm-inference`, `performance` | TL |  |
| AIC-ENG-056 | Export a model and validate numerical parity in a non-Python runtime. |  | `pytorch`, `deployment`, `testing` | TL/PyTorch pattern |  |
| AIC-ENG-057 | Add distributed data parallelism and ensure metric/state reduction is correct. |  | `pytorch`, `distributed`, `gpu-systems` | TL, IR-Attention pattern |  |
| AIC-ENG-058 | Implement a small inference service with versioned preprocessing and bounded batching. |  | `deployment`, `llm-inference`, `reliability` | DML/TL systems pattern |  |
| AIC-ENG-059 | Implement a custom C++ or CUDA operation and test device/dtype/stride cases. |  | `pytorch`, `gpu-systems`, `autograd` | TL |  |
| AIC-ENG-061 | Shard training with FSDP and estimate per-GPU memory for parameters, gradients, and optimizer state. |  | `pytorch`, `distributed`, `gpu-systems` | TL |  |

### Classic ML — less frequent

Classic ML implementations still appear, but candidates targeting AI engineering roles should prioritize the tracks above first.

| ID | Question | Difficulty | Tags | Evidence | Answer |
| --- | --- | --- | --- | --- | --- |
| AIC-ML-001 | Implement numerically stable softmax and cross-entropy. |  | `classical-ml`, `numerical-stability` | TL, [DML #23](https://www.deep-ml.com/problems/23) | Python |
| AIC-ML-002 | Fit linear regression with vectorized gradient descent. |  | `classical-ml`, `optimization` | TL, [DML #15](https://www.deep-ml.com/problems/15) | Python · Notebook |
| AIC-ML-003 | Fit logistic regression with stable binary cross-entropy. |  | `classical-ml`, `classification` | TL, [DML #106](https://www.deep-ml.com/problems/106) | Python · Notebook |
| AIC-ML-004 | Implement k-nearest-neighbor prediction and deterministic tie-breaking. |  | `classical-ml`, `distance` | TL, [DML #173](https://www.deep-ml.com/problems/173) | Python · Notebook |
| AIC-ML-005 | Implement k-means with empty-cluster handling. |  | `classical-ml`, `clustering` | TL, [DML #17](https://www.deep-ml.com/problems/17) | Python · Notebook |
| AIC-ML-006 | Find the best decision-tree split by weighted Gini impurity. |  | `classical-ml`, `trees` | [DML #138](https://www.deep-ml.com/problems/138) | Python · Notebook |
| AIC-ML-007 | Implement PCA with centered data and ordered components. |  | `classical-ml`, `linear-algebra` | [DML #19](https://www.deep-ml.com/problems/19) | Python |
| AIC-ML-008 | Implement 2D cross-correlation with padding and stride. |  | `deep-learning`, `computer-vision` | [DML #41](https://www.deep-ml.com/problems/41) | Python · Notebook |
| AIC-ML-009 | Compute binary metrics and ROC-AUC with tied scores. |  | `evaluation`, `ranking` | DML evaluation pattern | Python |
| AIC-ML-010 | Implement reservoir sampling over a stream of unknown length. |  | `sampling`, `streaming` | [DML #1145](https://www.deep-ml.com/problems/1145) | Python |
| AIC-ML-011 | Implement hinge loss and one linear-SVM update. |  | `classical-ml`, `margin-methods` | [DML #21](https://www.deep-ml.com/problems/21) | Notebook |
| AIC-ML-012 | Implement the perceptron update rule. |  | `classical-ml`, `online-learning` | DML neural-learning pattern | Notebook |
| AIC-ML-013 | Implement a feedforward network and backpropagation. |  | `deep-learning`, `gradients` | [DML #25](https://www.deep-ml.com/problems/25) | Notebook |
| AIC-ML-014 | Compute multiclass micro, macro, and weighted metrics. |  | `evaluation`, `class-imbalance` | DML evaluation pattern | Python |
| AIC-ML-015 | Implement multinomial Naive Bayes in log space. |  | `classical-ml`, `nlp` | [DML #817](https://www.deep-ml.com/problems/817) | Python |
| AIC-ML-016 | Implement low-rank matrix factorization over observed ratings. |  | `classical-ml`, `recommendation` | DML factorization pattern | Python |
| AIC-ML-017 | Implement one gradient-boosting residual-fitting step. |  | `classical-ml`, `ensembles` | [DML #344](https://www.deep-ml.com/problems/344) | Python |
| AIC-ML-018 | Split data reproducibly without leakage. |  | `data-preprocessing`, `reproducibility` | [DML #1058](https://www.deep-ml.com/problems/1058) | Python |
| AIC-ML-019 | Standardize validation data with training-only statistics. |  | `data-preprocessing`, `leakage` | [DML #16](https://www.deep-ml.com/problems/16) | Python |
| AIC-ML-020 | Encode missing values and unseen categories with frozen state. |  | `data-preprocessing`, `categorical-data` | DML preprocessing pattern | Python |
| AIC-ML-021 | Implement uniform, weighted, and stratified sampling. |  | `sampling`, `class-imbalance` | DML sampling pattern | Python |
| AIC-ML-022 | Merge sample-weighted streaming metric state. |  | `evaluation`, `streaming` | DML evaluation pattern | Python |

## PyTorch mock interview

For framework-specific example questions and full reference answers, use PyTorch-specific AI Coding: Example Questions and Answers. Its 60-minute mock interview covers tensor broadcasting, fitted preprocessing state, GPU-safe metrics, training/evaluation loops, and code review.

The question bank above owns the canonical IDs and taxonomy. The PyTorch page is a worked example, not a second bank.

## What to explain during the interview

1. State shapes, dtypes, assumptions, and expected outputs before coding.
2. Start with a correct baseline, then optimize the measured bottleneck.
3. Discuss time and space complexity, including large intermediate tensors and model state.
4. Handle numerical stability, empty inputs, invalid labels, ties, tool failures, and permission boundaries.
5. Write a normal-case test and at least one failure or boundary test.
6. Explain what changes for large datasets, accelerators, distributed execution, or production services.

## Evidence and tag policy

Where the evidence labels come from

The topic tags follow TorchLeet's useful interview-oriented taxonomy where it applies: `llm-decoding`, `llm-inference`, `modern-architectures`, `alignment-training`, `gpu-systems`, and `classical-ml`. This chapter adds `agentic-ai`, `retrieval`, `evaluation`, and `pytorch` where TorchLeet does not cover the skill directly.

Every question in the bank has at least one exact or close implementation match in a public practice catalog or a reported interview pattern:

- **TL:** [TorchLeet](https://github.com/Exorust/TorchLeet), which organizes PyTorch and LLM implementation exercises and supplies the tag vocabulary.
- **DML:** [Deep-ML](https://www.deep-ml.com/problems), a public machine-learning coding problem catalog.
- **IR-Attention:** reported attention implementation rounds at [Anthropic](https://www.inbyte.org/interview/anthropic/ml-programming-screen) and [Aleph Alpha](https://www.glassdoor.com/Interview/In-the-second-round-i-e-the-PyTorch-coding-round-the-task-was-to-implement-multi-head-causal-attention-from-scratch-Af-QTN_9123099.htm).
- **IR-Agent:** reported live agent-loop tasks summarized in an [Anthropic agent-coding report](https://aceoffer.app/interviews/anthropic/agent-coding) and an [OpenAI applied-engineering report](https://www.reddit.com/r/FAANGJobs/comments/1w6cjej/openai_applied_engineering_interview/).
- **IR-PyTorch:** a reported [broken PyTorch pipeline and training-loop round](https://www.reddit.com/r/computervision/comments/1qmwvwl/ml_engineer_pytorch_interview/).

An evidence label means the implementation primitive or interview pattern matches the source; it does not prove that a company currently uses this exact wording. Company names are therefore omitted unless a linked report describes essentially the same task. Prompts and answers here are original summaries, not copies of third-party wording.
