# aleph-alpha-inference

A [vLLM](https://github.com/vllm-project/vllm) plugin that serves Aleph Alpha
models. It adds:

| Model | Architecture | Reasoning parser | Tool call parser |
|---|---|---|---|
| [Bienenelfe 1](https://huggingface.co/Aleph-Alpha/Bienenelfe-1) | `Bienenelfe1ForCausalLM` | `bienenelfe1` | `bienenelfe1` |
| [Bienenelfe 1.1](https://huggingface.co/Aleph-Alpha/Bienenelfe-1.1) | `Bienenelfe1_1ForCausalLM` | `bienenelfe1` | `bienenelfe1` |
| [Bienenelfe Mini](https://huggingface.co/Aleph-Alpha/Bienenelfe-Mini) | `Bienenelfe1ForCausalLM` | `bienenelfe1` | `bienenelfe1` |

Bienenelfe Mini has the architecture of Bienenelfe 1 at a smaller width.
Bienenelfe 1.1 is Bienenelfe 1 with sparse attention: its full-attention layers
attend over a selection of the context. The plugin brings the kernels for it,
a bounded-replay sliding-window KV cache and the serving defaults it needs.

vLLM finds the plugin through its `vllm.general_plugins` entry point, so
installing the package is all the setup there is.

## Install

Each release supports one vLLM minor version, currently **vLLM 0.33**.

```sh
pip install aleph-alpha-inference
```

This installs the supported vLLM as well. To serve Bienenelfe 1 from an existing
vLLM 0.33 installation, such as the `vllm/vllm-openai:v0.33.0` image, without
touching its vLLM, torch or transformers:

```sh
pip install --no-deps aleph-alpha-inference
```

Bienenelfe 1.1 needs the package's other requirements too (`flash-attn-4`,
`nvidia-cutlass-dsl`, `quack-kernels`, `flashinfer-python`), so install it
with its dependencies there.

### Requirements of Bienenelfe 1.1

Bienenelfe 1.1 runs on NVIDIA GPUs with compute capability 10.x (e.g. B200) or
9.0 (H100). Bienenelfe 1 and Bienenelfe Mini run wherever vLLM does.

Some of its kernels are CUDA C++ extensions that compile on first use, which
takes a few minutes. They need a C++20 compiler and a CUDA 13 toolkit with
`nvcc`; without one, the `cuda` extra installs it:

```sh
pip install "aleph-alpha-inference[cuda]"
```

The plugin finds the extra's toolkit itself when `CUDA_HOME` is unset and
there is no other toolkit. The extra's libraries have only their versioned
names (`libcudart.so.13`), so the plugin adds the unversioned ones the build
links with (`libcudart.so`, `libnvrtc.so`, ...). The links are kept under
`~/.cache/aleph_alpha_inference` (or `$XDG_CACHE_HOME`) and passed to the
linker through `LIBRARY_PATH`. This also covers the kernels FlashInfer builds
on first use. A toolkit you choose with `CUDA_HOME` takes precedence.

The `vllm/vllm-openai` image has a compiler and `nvcc`, but its CUDA toolkit
lacks headers that torch's CUDA headers include, such as `cusparse.h`.
Install them before serving Bienenelfe 1.1 from that image:

```sh
apt-get install cuda-cccl-13-0 libcusparse-dev-13-0 libcusolver-dev-13-0
```

The compiled extensions go to `TORCH_EXTENSIONS_DIR` (torch's variable,
default `~/.cache/torch_extensions`). Keep that directory across restarts to
compile only once.

## Serve

```sh
vllm serve Aleph-Alpha/Bienenelfe-1 \
  --kv-cache-dtype fp8 \
  --reasoning-parser bienenelfe1 \
  --tool-call-parser bienenelfe1 \
  --enable-auto-tool-choice
```

For the BF16 weights, serve `Aleph-Alpha/Bienenelfe-1-BF16` and drop
`--kv-cache-dtype fp8`. Bienenelfe Mini is served the same way, as
`Aleph-Alpha/Bienenelfe-Mini`, with a tensor parallel size of 1.

Bienenelfe 1.1 is served the same way, without `--kv-cache-dtype`: its sparse
layers keep their keys and values in their own 4-bit format.

```sh
vllm serve Aleph-Alpha/Bienenelfe-1.1 \
  --reasoning-parser bienenelfe1 \
  --tool-call-parser bienenelfe1 \
  --enable-auto-tool-choice
```

`--kv-cache-dtype fp8` also works for Bienenelfe 1.1. It halves the KV cache of
the sliding-window layers and about doubles the tokens the cache holds; the
sparse layers keep their 4-bit format either way.

The plugin sets the vLLM options Bienenelfe 1.1 depends on: 128-token KV cache
blocks, a BF16 KV cache and FlashAttention 4. It rejects other block sizes
and attention backends. Bienenelfe 1.1 serves with a tensor parallel size of 1 or
2 (`--tensor-parallel-size 2`); data and expert parallelism work.

With a tensor parallel size of 2, each GPU keeps the keys and values of its
own two of the four key/value heads. The sparse layers select the tokens they
attend to with the queries and keys of the first key/value head, so both GPUs
compute those and select the same tokens. This needs the attention
projections of the checkpoint to be unquantized, as they are in
`Aleph-Alpha/Bienenelfe-1.1`.

vLLM's prefix caching is off by default for Bienenelfe 1.1, since it pays off
only for very long shared prefixes. Turn it on with
`--additional-config '{"prefix_caching": true}'`.

Thinking is on by default. Turn it off for a request with
`reasoning_effort: "none"` or `enable_thinking: false`:

```sh
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Aleph-Alpha/Bienenelfe-1",
    "messages": [{"role": "user", "content": "What is the capital of France?"}],
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

The `bienenelfe1` reasoning parser reads the same switch as the chat template,
so the response's `reasoning` and `content` are split correctly whichever way
thinking is set.

## Changes to vLLM

The plugin changes vLLM itself in every process it loads into, for every model
served there, not only Bienenelfe. A variable set to a value it does not accept
is ignored with a warning in the log, and its default applies:

| Variable | Purpose |
|---|---|
| `BIENENELFE_VLLM_DECODE_FAST_PATH` | `1` (default): skip vLLM's KV-cache bookkeeping on decode steps that cross no block boundary. `0`: off. `check`: run the bookkeeping anyway and assert that skipping it would have changed nothing. Installed only on the vLLM minor version it was checked against. |
| `BIENENELFE_VLLM_RELAX_FULL_GC` | `1` (default): run Python's full garbage collection 100x less often. `0`: keep the interpreter's threshold. |
| `BIENENELFE_VLLM_GC_UNTRACK` | `1` (default): keep vLLM's per-request token, block-hash and block lists out of Python's cyclic garbage collection, whose pauses otherwise grow with the context length. `0`: leave them tracked. A backport that vLLM 0.34 ships itself; the switch has no effect there. |
| `BIENENELFE_VLLM_DETERMINISTIC_MOE` | `1` (default): FlashInfer's CUTLASS MoE adds expert outputs in a fixed order, so repeated requests give identical logprobs, at up to 4% of the throughput. With more than one process (TP, PP, EP, multi-node), start with a fresh `VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR`. `0`: vLLM's fused finalize, which is not deterministic. Installed only on the vLLM minor version it was checked against. |
| `BIENENELFE_VLLM_STRIDE` | vLLM's repetition detection scans the output on every n-th generated token only. Default 32; `1` scans on every token, as vLLM does. |

## Development

```sh
uv run pytest -m "not gpu and not image"   # runs anywhere
uv run pytest -m gpu                       # needs a CUDA GPU supported by vLLM;
                                           # the Bienenelfe 1.1 kernel tests need
                                           # SM100 or SM90
uv run pytest -m image                     # needs nvcc, as the serving image has
```

## License

[Apache-2.0](LICENSE)
