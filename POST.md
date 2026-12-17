# Qwen4-35B-A3B Q4_K_M on an 8 GB RTX 3070: 49–57 tok/s in OpenCode and 60.6 tok/s with 126K input tokens

[OpenCode](https://opencode.ai/) is my coding harness of choice right now. It sends coding tasks to a large language model (LLM), uses tools to read files, apply edits, or run tests, and feeds the results back to the model. One thing I love about OpenCode is that I can swap in almost any LLM and keep the same MCP tools, skills, and permissions for CLI commands. [Here's my config](https://raw.githubusercontent.com/cole-maxwell1/dotfiles/refs/heads/main/.config/opencode/opencode.jsonc).

Lately, I've been running Qwen4 locally. I compiled [llama.cpp](https://github.com/ggml-org/llama.cpp) for Windows and set up the server as a Windows service. That's the real “open AI” in my opinion. With the context window set to 128K, I'm seeing **49–57 tok/s** while Qwen4 generates responses in OpenCode. I'm impressed that my gaming system with an 8 GB card can do that!

For my everyday coding tasks, I've found `Qwen4-35B-A3B` comparable to frontier models like GPT-5.6 Sol and GPT-6 Astra. Where I still run into trouble is on complex tasks that span many large files. The 128K window I've configured can fill up quickly in these scenarios. Even so, this feels like a major leap forward for those of us who self-host LLMs. For me, this is the first local model that will be usable for getting real work done.

If you want to try it, the [OpenCode provider example](https://github.com/cole-maxwell1/qwen4-8gb-llamacpp#using-qwen4-with-opencode) points to the launcher's OpenAI-compatible endpoint at `http://127.0.0.1:18080/v1`. Pick `local/qwen4-35b-a3b` in `/models`.

**My harware**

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

I also tested llama.cpp directly. I averaged **56.29 tok/s** across four prompts, then **54.48 tok/s** when I repeated the short suite the next day. One prompt asked Qwen4 to implement a least recently used (LRU) cache in Python with a configurable time to live (TTL) and tests. On the first run, Qwen4 generated that response at 54.75 tok/s.

The part that surprised me was how well generation held up when I filled most of the 128K window. I fed it progressively longer chunks of the llama.cpp docs and asked it to write an API guide. Each step generated 256 tokens.

| Actual input | Reused prefix | Decode |
|---:|---:|---:|
| 32,059 | 0 | 63.55 tok/s |
| 65,595 | 31,543 | 59.89 tok/s |
| 98,363 | 65,079 | 56.66 tok/s |
| 126,059 | 97,847 | 60.59 tok/s |

**How long did the last request actually take?** 77.4 seconds. The server reused 97,847 tokens from the previous request, spent 73.1 seconds processing 28,212 new input tokens, and generated the answer in 4.21 seconds. On a separate 4,209-token prompt with no cached input, the server processed 372.6 input tokens per second.

# How a 33.60 GiB model runs on an 8 GiB GPU

Qwen4 is a mixture-of-experts (MoE) LLM. An expert is a small neural network inside a MoE layer. Qwen4 picks which experts to use. llama.cpp picks which ones to keep on the GPU. For each token, a learned router in each of Qwen4's 40 layers scores that layer's 256 experts based on the token and its context. It selects the top eight. A separate [shared expert](https://github.com/ggml-org/llama.cpp/blob/cbb75a96b7249f211300db455ea02178a7859c14/src/models/qwen4exp.cpp#L1524-L1559) also runs for every token.

My setup keeps the routed experts in system RAM and reserves 2,304 MiB of VRAM for copies of their weights. As Qwen4 generates text, [llama.cpp tracks how often and how recently each expert was used](https://github.com/ggml-org/llama.cpp/blob/cbb75a96b7249f211300db455ea02178a7859c14/src/llama-moe-cache.cpp#L48-L55). For example, if the router keeps picking the same expert, it's more likely to stay on the GPU. If the router stops picking it, those earlier uses gradually count for less, making it easier to replace.

What if Qwen4 picks an expert that isn't cached? It still runs. Once the cache is full, my settings have the CPU handle about 85% of those misses. llama.cpp [prioritizes experts with higher recent usage](https://github.com/ggml-org/llama.cpp/blob/cbb75a96b7249f211300db455ea02178a7859c14/src/llama-moe-cache.cpp#L275-L296) for upload to the GPU. With the standard model, I saw a **66.18% expert cache hit rate** for batches of eight tokens or fewer.

Separately, Qwen4's built-in multi-token prediction (MTP) head proposes an extra token for the main model to verify. Across the four short prompts, the model accepted 418 of 599 proposals (about 70%).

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
| `--load-mode mmap --lazy-mode auto` | Map the GGUF file from the SSD and read rows from large embedding tables as needed. |

The [full settings guide](https://github.com/cole-maxwell1/qwen4-8gb-llamacpp#llamacpp-settings-explained) also covers prompt caching, vision, chat templates, and the server launcher.

**If you're close to the VRAM limit**, try `--moe-cache-mib 1408`. In a separate test with Huihui Q4_K_M, increasing the cache from 1,408 to 2,304 MiB raised generation speed from 49.28 to 56.05 tok/s, but peak sampled VRAM use rose from 7,301 to 7,961 MiB. That's a tight fit if you also use the card for your display.

I put the [full preset, exact model hashes, benchmark script, and raw timings on GitHub](https://github.com/cole-maxwell1/qwen4-8gb-llamacpp). There's also a Windows vs. WSL2 comparison. I tested one request at a time, with one run per context depth. I didn't score the generated code.

Anyone else running this on an 8 GB card with DDR4? I'd be interested in your CPU, RAM speed, expert cache size, and MTP acceptance rate, especially if you've tried the same prompts.
