# Qwen4-35B-A3B on an 8 GB RTX 3070

I see **49–57 tokens/s** while Qwen4 generates responses in [OpenCode](#using-qwen4-with-opencode). In a separate scripted benchmark, the standard single-file Q4_K_M with vision enabled averaged **56.29 tokens/s** across four prompts. A request with **126,059 input tokens** decoded at **60.59 tokens/s** with a reused prefix.

[Server preset](configs/models.ini) · [Settings explained](#llamacpp-settings-explained) · [All 10 runs](benchmarks/results.md) · [Raw timings](benchmarks/raw-results.jsonl) · [Community post draft](POST.md)

## Test machine

| Component | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 3070 desktop, 8 GiB VRAM |
| CPU | AMD Ryzen 7 5800X, 8 cores / 16 threads |
| Memory | 32 GiB DDR4-3600 (4 × 8 GiB) |
| Model storage | Two 2 TB SATA SSDs in Windows Storage Spaces |
| OS | Windows 11 Pro, 64-bit |
| Runtime | llama.cpp b13395, CUDA 12.9 |

## What fits in 8 GB?

The GGUF is **33.60 GiB**. llama.cpp memory-maps it from SSD, keeps the routed experts for 40 layers in host memory and caches frequently used experts in 2,304 MiB of VRAM. The GPU also runs the shared layers and a one-token MTP draft. The vision projector runs on the CPU.

| Standard Q4_K_M, native Windows | Measurement |
|---|---:|
| Uncached prompt processing, 4,209 tokens | 372.6 tokens/s |
| Python LRU cache prompt, 256 output tokens | 54.75 tokens/s |
| Four-prompt mean decode, first run / next day | 56.29 / 54.48 tokens/s |
| Highest sampled GPU use, first low-I/O run | 7,955 MiB |
| Configured context, one slot | 131,072 tokens |

The long test extended the same llama.cpp documentation at each step. **Decode** is the rate after prompt processing. The last request took 77.4 seconds end to end: 97,847 tokens were already cached, 28,212 were processed, and 256 were generated in 4.21 seconds. This was one run per depth.

| Input tokens | Reused | Newly processed | Decode (tokens/s) |
|---:|---:|---:|---:|
| 32,059 | 0 | 32,059 | 63.55 |
| 65,595 | 31,543 | 34,052 | 59.89 |
| 98,363 | 65,079 | 33,284 | 56.66 |
| 126,059 | 97,847 | 28,212 | 60.59 |

## Reproduce on Windows

Run the commands from the repository root. You need Git, a CUDA build of `llama-server.exe`, the Hugging Face CLI (`hf`) for the downloads, and Python 3.10+ for the benchmark. No Python packages are required by the benchmark itself.

### 1. Get the tested source

The benchmark reads its prompts from this checkout even if you're using a prebuilt server.

```powershell
git clone https://github.com/cole-maxwell1/qwen4-8gb-llamacpp.git
cd qwen4-8gb-llamacpp
git clone https://github.com/ggml-org/llama.cpp.git
git -C llama.cpp checkout --detach cbb75a96b7249f211300db455ea02178a7859c14
```

Use a compatible `llama-server.exe` on `PATH`, or build the tested revision below. The launcher prefers `build\bin\llama-server.exe`. Check `--version` and `--help` for support for `--moe-cache-cpu-share`, `--lazy-mode` and `draft-mtp`.

<details>
<summary>Build b13395 from source (RTX 3070)</summary>

The original build used MSVC 19.44, CUDA 12.9, CMake 3.31, Ninja and SM 86. In an x64 Visual Studio Developer PowerShell with the CUDA toolkit on `PATH`:

```powershell
cmake -S llama.cpp -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DGGML_CUDA_NCCL=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_OPENSSL=OFF
cmake --build build --parallel 7 --target llama-server
.\build\bin\llama-server.exe --version
.\build\bin\llama-server.exe --list-devices
```

Use your GPU's compute capability instead of `86` if building for another card. Keep the CUDA runtime and cuBLAS DLLs on `PATH`.
</details>

### 2. Download the exact weights

The [LM Studio Community release](https://huggingface.co/lmstudio-community/Qwen4-35B-A3B-GGUF/tree/bfb8d610311d828f233e15a756c7e99210ec1bf2) matches both tested SHA-256 hashes. Allow about 35 GiB for the two files on a fast SSD.

```powershell
hf download lmstudio-community/Qwen4-35B-A3B-GGUF Qwen4-35B-A3B-Q4_K_M.gguf mmproj-Qwen4-35B-A3B-BF16.gguf --revision bfb8d610311d828f233e15a756c7e99210ec1bf2 --local-dir models
Get-FileHash .\models\*.gguf -Algorithm SHA256 | Format-List
```

Compare with [SHA256SUMS](benchmarks/SHA256SUMS). The third entry is optional.

<details>
<summary>Optional: reproduce the Huihui cache comparison</summary>

```powershell
hf download prithivMLmods/Huihui-Qwen4-35B-A3B-abliterated-GGUF Huihui-Qwen4-35B-A3B-abliterated.Q4_K_M.gguf --revision cfec1546cbe6cf53727de94b01e33c160593a112 --local-dir models
```

Uncomment the last two lines in `configs/models.ini`. This preset uses the same BF16 vision projector as standard. Start a fresh server for each trial and pass `--model huihui` to the benchmark. For the smaller cache trial change `moe-cache-mib` to `1408` and restart.
</details>

### 3. Start the server

Close other GPU-heavy applications first. The server binds to `127.0.0.1:18080`, accepts one request at a time and loads one model on demand.

```powershell
.\scripts\start-server.cmd
```

Leave this terminal open. For everyday coding, [connect OpenCode](#using-qwen4-with-opencode). To reproduce the measurements, run the benchmark first, before any client loads a model.

### 4. Run the benchmark

In a second terminal, from the same directory:

```powershell
python .\scripts\benchmark.py --deep
```

Omit `--deep` for just the short suite and two vision checks. Start with a fresh router for each run. The script records timings in `runs/`, leaves the server running and never unloads an existing model. Stop the server with Ctrl+C.

## Using Qwen4 with OpenCode

I run llama.cpp as a Windows service and connect [OpenCode](https://opencode.ai/docs/) through its OpenAI-compatible API. OpenCode is the coding harness: it sends the task and relevant code to Qwen4, runs tools the model requests (such as reading files, editing code or running tests), then sends the results back for the next step.

The **49–57 tokens/s** range is what I see during generation in everyday coding sessions. It's separate from the ten scripted trials. A complete task also includes prompt processing, tool calls and time spent waiting for commands to finish.

To try it on the same PC, the launcher above provides the same API on localhost. Merge this [OpenCode V2 provider](https://opencode.ai/docs/providers#custom) into `opencode.jsonc` in the project you want to work on, or `~/.config/opencode/opencode.jsonc` for all projects:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "providers": {
    "local": {
      "name": "Local llama.cpp",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": { "baseURL": "http://127.0.0.1:18080/v1" },
      "models": {
        "qwen4-35b-a3b": {
          "name": "Qwen4 35B A3B",
          "capabilities": {
            "tools": true,
            "input": ["text", "image"],
            "output": ["text"]
          },
          "limit": { "context": 131072, "output": 8192 }
        }
      }
    }
  }
}
```

In OpenCode, use `/models` to select **Qwen4 35B A3B** (`local/qwen4-35b-a3b`). The model ID matches the section in `configs/models.ini`. The example caps each reply at 8,192 tokens within the server's 131,072-token window. If you change `ctx-size`, update `limit.context` too.

Try this in the benchmark repo to check that tool calls work:

> Read `scripts/benchmark.py` and `benchmarks/results.md`. Which requests count toward mean decode speed? Cite the relevant lines.

## llama.cpp settings explained

The [preset](configs/models.ini) uses `version = 1` for the file format. `[*]` supplies shared defaults; each named section defines a model ID. The three caches below serve different purposes: model weights, the active conversation, and saved prompts.

### Model and GPU memory

| Preset setting | What it does |
|---|---|
| `model` | Points to the GGUF file containing the model weights. |
| `load-mode = mmap` | Maps the file into memory so Windows can load pages as they're accessed. |
| `lazy-mode = auto` | Reads rows of very large embedding tables on demand. |
| `gpu-layers = all` | Places all eligible layers on the GPU, subject to the expert override below. |
| `n-cpu-moe = 40` | Keeps the selectable parts of all 40 mixture-of-experts (MoE) layers in system RAM. |
| `moe-cache-mib = 2304` | Reserves 2,304 MiB of VRAM to reuse frequently selected experts. |
| `moe-cache-cpu-share = 0.85` | Once the cache is full, targets 85% of misses for CPU computation instead of copying those experts to the GPU. |
| `mmproj` | Points to the vision projector that converts images into inputs Qwen4 can use. |
| `mmproj-offload = false` | Runs that projector on the CPU to save VRAM. |

### Context and prompt reuse

| Preset setting | What it does |
|---|---|
| `ctx-size = 131072` | Sets the token budget for instructions, history, files, tool results and the reply combined. |
| `parallel = 1` | Gives one active request the full context window. |
| `flash-attn = on` | Uses a memory-efficient GPU implementation of attention. |
| `cache-type-k = q8_0`, `cache-type-v = q8_0` | Stores attention keys and values (KV) for past tokens at 8-bit precision to save memory. |
| `kv-offload = true` | Keeps the active KV cache on the GPU. |
| `kv-unified = true` | Uses one KV memory pool shared across sequences. |
| `cache-ram = 512` | Caps saved prompt states in system RAM at 512 MiB. |
| `ctx-checkpoints = 8` | Keeps up to eight restore points per slot to avoid reprocessing an entire prompt after edits. |

### Generation and tool calls

| Preset setting | What it does |
|---|---|
| `spec-type = draft-mtp` | Uses Qwen4's built-in multi-token prediction (MTP) head to propose tokens for the main model to verify. |
| `spec-draft-n-max = 1` | Proposes at most one extra token per step. |
| `threads = 5`, `threads-batch = 4` | Uses five CPU threads for generation and four for batched prompt processing. |
| `batch-size = 2048`, `ubatch-size = 512` | Accepts up to 2,048 tokens per logical batch and processes them in chunks of at most 512 to limit peak memory. |
| `jinja = true` | Applies the model's chat template to format messages and tool definitions. |
| `load-on-startup = false` | Starts the router without loading the model into memory. |

### Server launcher

| [Launcher](scripts/start-server.cmd) flag | What it does |
|---|---|
| `--host 127.0.0.1`, `--port 18080` | Listens only on this PC, on port 18080. |
| `--models-preset configs/models.ini` | Reads the model IDs and settings above. |
| `--models-max 1`, `--models-autoload` | Loads the requested model on demand and keeps at most one loaded. |
| `--sleep-idle-seconds 900` | Puts the model to sleep after 15 idle minutes to free memory. |
| `--timeout 3600` | Allows up to an hour for server network reads or writes. |

## Tuning for a different PC

- **Short on VRAM?** Start with `moe-cache-mib = 1408`. In the Huihui comparison this freed about 660 MiB of sampled GPU memory at a cost of 6.77 tokens/s. Check for shared GPU memory use in Task Manager.
- **Slow first prompt?** Keep `load-mode = mmap` and `lazy-mode = auto`, use an SSD and allow for a cold start. The first low-I/O Windows run took 27.55 s to load the standard model. Load time is separate from decode.
- **Comparing quants?** Match the file hash, draft KV type, expert cache and context. A smaller file can require more GPU memory. See the [quantization comparison](benchmarks/quantization-comparison.md) and [Windows vs. WSL2](benchmarks/windows-vs-wsl.md).

If you share a run, include your GPU, CPU, RAM speed, model hash, llama.cpp revision, actual input and cached tokens, and whether MTP was enabled. Measurements here are throughput tests, not a coding-quality evaluation.

The [MIT license](LICENSE) covers this repository's code and documentation. Model weights and llama.cpp are separate upstream downloads.
