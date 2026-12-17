# Qwen4-35B-A3B Q4_K_M on an 8 GB RTX 3070: 49–57 tok/s in OpenCode and 60.6 tok/s decoding at 126K input

I use [OpenCode](https://opencode.ai/) as my coding harness and run Qwen4 locally through llama.cpp as a Windows service. OpenCode sends the task to Qwen4, runs tools to read files, apply edits or run tests, then feeds the results back to the model. I'm seeing **49–57 tok/s** while Qwen4 generates responses. That's my day-to-day observation; a full coding task also takes time to process input and run tools.

If you want to try it, the [OpenCode provider example](https://github.com/cole-maxwell1/qwen4-8gb-llamacpp#using-qwen4-with-opencode) points to the launcher's OpenAI-compatible endpoint at `http://127.0.0.1:18080/v1`. Pick `local/qwen4-35b-a3b` in `/models`. The 128K window leaves room for code, conversation history and test output.

**My setup**

| Component | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 3070 desktop, 8 GiB VRAM |
| CPU | AMD Ryzen 7 5800X, 8 cores / 16 threads |
| Memory | 32 GiB DDR4-3600 (4 × 8 GiB) |
| Model storage | Two 2 TB SATA SSDs in Windows Storage Spaces |
| OS | Windows 11 Pro, 64-bit |
| Runtime | llama.cpp b13395, CUDA 12.9 |
| Model | LM Studio Community Q4_K_M (33.60 GiB), BF16 vision projector on CPU |

**Scripted benchmarks**

I also tested llama.cpp directly. I got **56.29 tok/s** across four prompts, then **54.48 tok/s** when I repeated the short suite the next day. The Python prompt (an LRU cache with a TTL and tests) ran at 54.75 tok/s in the first run.

The part that surprised me was how well generation held up when I filled most of the 128K window. I fed it progressively longer chunks of the llama.cpp docs and asked it to write an API guide. Each step generated 256 tokens.

| Actual input | Reused prefix | Decode |
|---:|---:|---:|
| 32,059 | 0 | 63.55 tok/s |
| 65,595 | 31,543 | 59.89 tok/s |
| 98,363 | 65,079 | 56.66 tok/s |
| 126,059 | 97,847 | 60.59 tok/s |

**How long did the last request actually take?** 77.4 seconds. It spent 73.1 seconds processing 28,212 new input tokens and 4.21 seconds generating the answer. That's a warm-prefix test. On a separate uncached 4,209-token prompt I saw 372.6 tok/s prefill.

**How a 33.60 GiB model runs on an 8 GiB GPU**

Qwen4 only uses a subset of its experts for each token. I keep the full set in system RAM and cache the frequently used ones on the GPU. The server reported a 66% expert cache hit rate on small batches. The main model also accepted about 70% of the tokens proposed by its built-in draft predictor across the four short prompts.

| llama.cpp flags | What they do |
|---|---|
| `-ngl all --n-cpu-moe 40` | Run eligible layers on the GPU but keep the routed experts for all 40 layers in system RAM. |
| `--moe-cache-mib 2304` | Set aside 2,304 MiB of VRAM for frequently used experts. |
| `--moe-cache-cpu-share 0.85` | Once that cache fills, have the CPU handle about 85% of misses instead of copying experts to the GPU. |
| `--spec-type draft-mtp --spec-draft-n-max 1` | Let Qwen4 propose one extra token per step for the main model to verify. |
| `-c 131072 -np 1` | Give one active request a 128K window for input and output combined. |
| `-fa on -ctk q8_0 -ctv q8_0` | Use Flash Attention and store the keys and values for previous tokens at 8-bit precision to save VRAM. |
| `-t 5 -tb 4` | Use five CPU threads for generation and four for processing prompts. |
| `-b 2048 -ub 512` | Batch up to 2,048 tokens, processing at most 512 at once to limit peak memory. |
| `--load-mode mmap --lazy-mode auto` | Map the GGUF from SSD and read rows from large embedding tables as needed. |

The [full settings guide](https://github.com/cole-maxwell1/qwen4-8gb-llamacpp#llamacpp-settings-explained) also covers prompt caching, vision, chat templates and the server launcher.

**If you're close to the VRAM limit**, try `--moe-cache-mib 1408`. In a separate test with the Huihui Q4_K_M, going from 1,408 to 2,304 MiB took decode from 49.28 to 56.05 tok/s, but sampled VRAM use went from 7,301 to 7,961 MiB. That's a tight fit if you also use the card for your display.

I put the [full preset, exact model hashes, benchmark script and raw timings on GitHub](https://github.com/cole-maxwell1/qwen4-8gb-llamacpp). There's also a Windows vs. WSL2 comparison. These are single-stream throughput measurements, with one run per depth. I didn't score the generated code.

Anyone else running this on an 8 GB card with DDR4? I'd be interested in your CPU, RAM speed, expert cache size and MTP acceptance, especially if you've tried the same prompts.
