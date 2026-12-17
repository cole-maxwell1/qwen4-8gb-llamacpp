# Qwen4-35B-A3B on an 8 GB RTX 3070

**56.29 tokens/s** averaged over four prompts on a Ryzen 7 5800X, 32 GiB of DDR4-3600 and one desktop RTX 3070. A separate request with **126,059 input tokens** decoded at **60.59 tokens/s** with a reused prefix. The model was the standard single-file Q4_K_M, with vision enabled.

[Server preset](configs/models.ini) · [All 10 runs](benchmarks/results.md) · [Raw timings](benchmarks/raw-results.jsonl) · [Community post draft](POST.md)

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

### 3. Launch and benchmark

Close other GPU-heavy applications first. The server binds to `127.0.0.1:18080`, accepts one request at a time and loads one model on demand.

```powershell
.\scripts\start-server.cmd
```

In a second terminal, from the same directory:

```powershell
python .\scripts\benchmark.py --deep
```

Omit `--deep` for just the short suite and two vision checks. Start with a fresh router for each run. The script records timings in `runs/`, leaves the server running and never unloads an existing model. Stop the server with Ctrl+C. For chat clients use `http://127.0.0.1:18080/v1` and model ID `qwen4-35b-a3b`.

## Tuning for a different PC

- **Short on VRAM?** Start with `moe-cache-mib = 1408`. In the Huihui comparison this freed about 660 MiB of sampled GPU memory at a cost of 6.77 tokens/s. Check for shared GPU memory use in Task Manager.
- **Slow first prompt?** Keep `load-mode = mmap` and `lazy-mode = auto`, use an SSD and allow for a cold start. The first low-I/O Windows run took 27.55 s to load the standard model. Load time is separate from decode.
- **Comparing quants?** Match the file hash, draft KV type, expert cache and context. A smaller file can require more GPU memory. See the [quantization comparison](benchmarks/quantization-comparison.md) and [Windows vs. WSL2](benchmarks/windows-vs-wsl.md).

If you share a run, include your GPU, CPU, RAM speed, model hash, llama.cpp revision, actual input and cached tokens, and whether MTP was enabled. Measurements here are throughput tests, not a coding-quality evaluation.

The [MIT license](LICENSE) covers this repository's code and documentation. Model weights and llama.cpp are separate upstream downloads.
