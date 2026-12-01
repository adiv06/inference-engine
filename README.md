# GPT-2 inference engine

A from-scratch GPT-2 inference engine in C++, built to understand where time goes
in autoregressive text generation and how much each classic optimization buys.
The engine loads the public GPT-2 Small checkpoint, runs the full decoder stack
with plain `std::vector<float>` math and no external libraries, and generates
text with greedy decoding. Its output is checked token for token against the
Hugging Face PyTorch implementation.

Around the engine sits a measurement effort: CPU optimization experiments on the
C++ code, a PyTorch study of batched prefill, KV caching, rolling KV with
sliding-window attention and INT8 weights on GPT-2 Small and Large, and a
CPU-thread-scaling and NVIDIA A10 comparison for GPT-2 Large.

## Contents

- [How inference works here](#how-inference-works-here)
- [Repository layout](#repository-layout)
- [Quick start (local C++)](#quick-start-local-c)
- [Changing the prompt and reading the output](#changing-the-prompt-and-reading-the-output)
- [Optimizations implemented](#optimizations-implemented)
- [Results summary](#results-summary)
- [GPT-2 Large benchmark study](#gpt-2-large-benchmark-study)
- [Run on a Modal A10G](#run-gpt-2-on-a-modal-a10g)
- [Correctness checks](#correctness-checks)
- [Known limitations](#known-limitations)

## How inference works here

GPT-2 is a decoder-only transformer. It generates text by repeatedly predicting
one next token. Given "The capital of France is", the model scores every token in
its 50,257-token vocabulary, the engine picks the highest-scoring one (greedy
decoding), appends it to the sequence, and asks the same question again about the
longer sequence.

Generation has two phases:

- **Prefill** processes the prompt and scores the first new token.
- **Decode** processes only the newest token each step, until the token limit or
  the end-of-text token (ID 50256) is reached.

Each forward pass does the following (GPT-2 Small dimensions in parentheses):

1. **Embed.** Look up the token's vector and add the learned vector for its
   position: `token_embeddings[id] + position_embeddings[pos]` (768 floats; up to
   1,024 positions).
2. **Run 12 transformer blocks.** Each block is:
   - LayerNorm, then one linear layer producing packed Q, K and V (768 to 2,304).
   - Causal multi-head self-attention over 12 heads of 64 dimensions:
     `softmax(QKᵀ / sqrt(d_k) + M) V`, where `M` masks future positions. Then an
     output projection and a residual add.
   - LayerNorm, then an MLP that expands 768 to 3,072, applies GELU (tanh
     approximation) and projects back to 768, followed by a second residual add.
3. **Score.** Apply a final LayerNorm, then take the dot product of the last
   position's vector with every row of the token embedding table (weights are
   tied). This gives 50,257 logits.
4. **Select.** Take the argmax, append it to the sequence and repeat.

The architecture walkthrough used for presenting this project is in
`GPT-2 architecture.pptx` and `how_to_present.txt`.

## Repository layout

| Path | Contents |
|---|---|
| `main.cpp` | Entry point. Loads weights, runs a five-run cached-generation benchmark and verifies the output. |
| `helpers.h` | The engine: weight loading, LayerNorm, linear layers, attention (full and cached), GELU, `forward()` and `forward_cached()`, and the `KVCache` type. |
| `gpt2_cpu.ipynb` | PyTorch reference notebook. Exports weights, checks each layer against PyTorch, tokenizes prompts, decodes output IDs and runs the PyTorch CPU comparison. |
| `exports/` | Little-endian float32 `.bin` weight files written by the notebook (git-ignored). |
| `benchmarks.txt` | Lab notebook of the six numbered C++ and PyTorch experiments, with settings, raw run times and caveats. |
| `modal_gpu.py`, `cuda/` | Launcher that builds and runs the engine on a Modal A10G with NVCC, plus a CUDA smoke test. |
| `modal_tools/export_gpt2.py` | Builds the float32 exports from the checkpoint and verifies its SHA-256. Used by every Modal image. |
| `study/`, `study_modal.py`, `study_results/` | GPT-2 Small optimization study: batched prefill, KV caching, rolling KV and INT8 MLP weights on CPU and GPU. See [study/README.md](study/README.md). |
| `study/linear_traversal/` | Matched benchmark of the C++ linear-layer loop reordering. See [its README](study/linear_traversal/README.md). |
| `large_modal.py`, `large_study/`, `large_results/` | GPT-2 Large study: CPU thread scaling from 1 to 256 threads and an A10. See [REPRODUCE.md](large_study/REPRODUCE.md). |
| `output/pdf`, `output/pptx` | Written report and slide deck for the GPT-2 Large study. |
| `gpt3/` | Planned follow-up: dense versus locally banded attention, as described in the GPT-3 paper. |

## Quick start (local C++)

You need a C++17 compiler (Clang, GCC or MSVC) and Python with `torch` and
`transformers` for the one-time weight export.

**1. Export the weights.** Open `gpt2_cpu.ipynb` and run the cells that write
`exports/`: the embedding tables, the per-layer tensors for all 12 blocks, and
the final LayerNorm. Each block contributes `block<N>_ln1_*`, `qkv_*`,
`attn_out_*`, `ln2_*`, `fc_*` and `mlp_out_*` files. The same layout is produced
non-interactively by `modal_tools/export_gpt2.py`.

**2. Build.**

```sh
# macOS / Linux
clang++ -std=c++17 -O2 main.cpp -o inference

# Windows (MSVC)
cl /EHsc /std:c++17 /O2 main.cpp /Fe:inference.exe
```

**3. Run from the repository root,** because `exports/` is resolved relative to
the working directory:

```sh
./inference
```

The program prints per-run times and token counts, the average and median time,
overall throughput in tokens per second, whether all five generated sequences
agree, and the full sequence of token IDs including the prompt.

## Changing the prompt and reading the output

The engine works on token IDs, not text, so the tokenizer stays in Python:

1. In the notebook, run the prompt cell. It prints a line like
   `const std::vector<int> prompt = {2061, 318, ...};`.
2. Paste that line over `prompt` in `main.cpp` and rebuild.
3. Paste the "Full sequence" IDs from the C++ output into the notebook's decode
   cell to see the generated text.

The generation length is `max_new_tokens` in `main.cpp` (currently 50).

## Optimizations implemented

Each step was measured and checked against the previous one before moving on.

1. **Baseline.** Straightforward matrix math with the loop order
   `(row, out, in)`. For a weight stored as `[in, out]`, the inner loop jumps a
   whole row of memory on every step. For the 768 by 3,072 MLP up-projection the
   stride is 12,288 bytes.
2. **Contiguous linear loop.** The loop order becomes `(row, in, out)`. One input
   value is reused across a whole weight row that is read sequentially, and
   partial sums accumulate in `double`. The stride drops to 4 bytes.
3. **KV caching.** Each layer keeps the keys and values of every processed token
   (`KVCache` in `helpers.h`). A decode step processes one token and attends over
   the cache instead of recomputing the whole prefix, so per-token work stops
   growing with the full sequence length in the dense layers.
4. **Output parallelism.** The linear and vocabulary projections are split into
   contiguous output ranges across worker threads (measured with Grand Central
   Dispatch on macOS). This lives in the experiment harness described in
   `benchmarks.txt`, not in the shipped `main.cpp`.

Not yet implemented in the C++ engine: batched prefill (the C++ engine feeds the
prompt through one token at a time), INT8 weights, SIMD kernels and GPU kernels.
The PyTorch studies below measure the first two; the Modal setup is in place for
the last.

## Results summary

All numbers are medians from `benchmarks.txt`, GPT-2 Small, batch size 1, greedy
decoding, FP32, five runs per configuration unless noted. Experiments 1 to 4 ran
on an Intel machine (compiler MSVC, 5-token prompt, 20 generated tokens);
experiments 5 and 6 ran on an Apple M6.

| Experiment | Result |
|---|---|
| Linear loop reordering, no cache | 62.8 s (single run) to 6.7 s median. The earlier single-run comparison was 7.09x. |
| Matched rerun on Apple M6, one thread | Strided to contiguous: 23.37 s to 2.46 s total, 9.50x. Time inside linear layers: 22.98 s to 2.08 s, 11.05x. |
| Adding KV caching to the contiguous loop | 6.70 s to 1.16 s median, 5.75x. Prompt-end logits matched the uncached run exactly. |
| C++ against PyTorch (cached, median) | C++ is 1.37x faster than 1-thread PyTorch (1.16 s against 1.60 s). 10-thread PyTorch is 1.51x faster than the C++ code. |
| Output parallelism on Apple M6 (cached) | 0.530 s with 1 partition to 0.229 s with 12, a 2.31x speedup. The vocabulary projection is 67% of single-worker time and block linear layers are 31%. |

Read these with the caveats in `benchmarks.txt`. The first uncached runs were
unusually slow for a reason that was not established. The C++ and PyTorch runs
were not measured under identical conditions. The uncached baseline has only one
measurement.

## GPT-2 Large benchmark study

The study covers 16, 64, and 256 prompt tokens, eight configurations, and
three warm timing runs per configuration. It includes CPU thread pools of
1, 4, 8, 16, 32, 64, 128, and 256, plus the NVIDIA A10. The 128- and
256-thread tests ran under a 64-core allocation.

- [10-page results report](output/pdf/GPT-2%20Large%20results.pdf)
- [Results presentation](output/pptx/GPT-2%20Large%20speedup.pptx)
- [Raw results bundle](large_results/GPT-2%20Large%20raw%20results.zip)
- [All 648 timing trials](large_results/trials.csv) and [summary medians](large_results/summary.csv)
- [Plots](large_results/figures), [GPU counters](large_results/ncu-metrics.csv), and [response scores](large_results/responses.csv)
- [Modal reproduction commands](large_study/REPRODUCE.md)

GPT-2 Large has 36 layers, 20 heads and 1,280 features per token. The eight
configurations combine four switches: batched prefill, KV caching, a 32-token
sliding window with ring-buffer cache, and a fused FlashAttention kernel. `all`
enables all four.

| Case | Batched prefill | KV cache | Sliding window | Flash attention |
|---|:-:|:-:|:-:|:-:|
| `base` | | | | |
| `batch` | yes | | | |
| `cache` | | yes | | |
| `flash` | | | | yes |
| `ring` | | yes | yes | |
| `batch_cache` | yes | yes | | |
| `batch_ring` | yes | yes | yes | |
| `all` | yes | yes | yes | yes |

Headline total times for 256 prompt tokens and eight generated tokens (median of
three warm runs, from `large_results/summary.csv`):

| Backend | `base` | `batch_cache` | `all` |
|---|---:|---:|---:|
| CPU, 1 thread | 70.9 s | 6.0 s | 6.1 s |
| CPU, 4 threads | 48.8 s | 3.0 s | 3.0 s |
| CPU, 64 threads | 47.4 s | 1.9 s | 1.7 s |
| CPU, 256 threads | 69.4 s | 3.2 s | 2.7 s |
| NVIDIA A10 (FP16) | 2.5 s | 0.08 s | 0.07 s |

CPU scaling flattens past 64 threads and gets worse at 128 and 256, which ran
under a 64-core cap. The GPU runs FP16 while CPUs run FP32, so the CPU-to-GPU
comparison includes both precision and backend differences. These are
end-to-end implementation measurements, not hardware peak throughput.

The earlier GPT-2 Small CPU traversal optimization has a separate
[matched timing dataset](large_results/linear-traversal.csv),
[summary](large_results/linear-traversal.json), and
[reproduction instructions](study/linear_traversal/README.md).

The GPT-2 Large runner is in `large_modal.py` and `large_study/`.
The `study_results/` directory contains the earlier GPT-2 Small study; its
[workload, controls and counter definitions](study/README.md) are documented
separately.

## Run GPT-2 on a Modal A10G

From the repository root, Codex or a developer can launch either job:

```sh
.venv/bin/modal run modal_gpu.py::infer
.venv/bin/modal run modal_gpu.py::smoke
```

The first command uploads the working C++ and CUDA sources, builds the executable with NVCC for compute capability 8.6, and runs the five-pass benchmark on the same remote machine. Output streams to the terminal. Modal stops the ephemeral app when the command finishes.

The existing inference operations run on the remote CPU. To use the attached GPU for an operation, define a host-callable function in a `.cu` file under `cuda/`, declare it in a header, and call it from the inference code. The launcher compiles and links those CUDA files into the benchmark. The separate smoke command compiles a small kernel, launches it, and checks the value copied back from device memory.

The inference image builds the notebook's little-endian float32 exports from the public GPT-2 checkpoint, verifies its SHA-256, and caches the weights on Modal. Editing project sources reuses the weight layer.

On a new machine, run the one-time setup first:

```sh
python3 -m venv .venv
.venv/bin/pip install 'modal>=1,<2'
.venv/bin/modal token new
```

The Modal commands allocate remote workers and can use billed compute.

## Correctness checks

- The notebook compares each stage (embeddings, LayerNorm, Q/K/V, attention
  weights, attention output, MLP, a full block, the 12-block stack and the final
  LayerNorm) against PyTorch, then checks generated token IDs end to end.
- The first-step logits of the baseline C++ engine had 0 of 50,257 values outside
  tolerance, with a maximum absolute error of about 1e-4.
- Cached and uncached paths produce identical prompt-end logits and identical
  generated sequences.
- `main.cpp` generates five sequences and reports whether they all match, then
  compares the first against a stored reference.
- Every PyTorch configuration in `benchmarks.txt` reproduced the verified C++
  reference sequence.

## Known limitations

- `main.cpp` compares its output against a hardcoded reference sequence that
  belongs to the earlier prompt (`The capital of France is`). With the current
  prompt, the line "Matches uncached reference sequence" prints `NO` even
  though the five runs agree. Update `expected_sequence` when you change the
  prompt.
- Linear layers and the vocabulary projection accumulate in `double`, while
  PyTorch uses FP32. This helps match logits but costs speed.
- C++ prefill is sequential and computes a full vocabulary projection for every
  prompt token, although only the last one is needed.
- The `exports/` directory, compiled binaries and `.venv` are git-ignored. You
  must regenerate the exports on each new machine.
- Results cover short prompts and a small number of generated tokens, and the
  C++ and PyTorch comparisons were not run under identical system conditions.
  Three or five repetitions show run-to-run variation but do not establish
  statistical significance.
