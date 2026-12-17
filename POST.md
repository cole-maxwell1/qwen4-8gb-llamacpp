# Qwen4-35B-A3B Q4_K_M on an RTX 3070 8 GB + 32 GB DDR4: 56 tok/s on short prompts, 60.6 tok/s decoding at 126K input

I wanted to see what an 8 GB card could do with the standard Q4_K_M and vision enabled. I got **56.29 tok/s** across four prompts on native Windows, then **54.48 tok/s** when I repeated the short suite the next day. The Python prompt (an LRU cache with a TTL and tests) ran at 54.75 tok/s in the first run.

The part that surprised me was how well generation held up when I filled most of the 128K window. I fed it progressively longer chunks of the llama.cpp docs and asked it to write an API guide. Each step generated 256 tokens.

| Actual input | Reused prefix | Decode |
|---:|---:|---:|
| 32,059 | 0 | 63.55 tok/s |
| 65,595 | 31,543 | 59.89 tok/s |
| 98,363 | 65,079 | 56.66 tok/s |
| 126,059 | 97,847 | 60.59 tok/s |

**How long did the last request actually take?** 77.4 seconds. It spent 73.1 seconds processing 28,212 new input tokens and 4.21 seconds generating the answer. That's a warm-prefix test. On a separate uncached 4,209-token prompt I saw 372.6 tok/s prefill.

**Setup:** desktop RTX 3070 8 GB, Ryzen 7 5800X, 32 GB DDR4-3600, SSD, native Windows, llama.cpp b13395 with CUDA 12.9. I used the LM Studio Community single-file Q4_K_M (33.60 GiB) with the BF16 vision projector on CPU.

These are the settings I'd start with on a similar PC:

```text
-ngl all --n-cpu-moe 40 --moe-cache-mib 2304 --moe-cache-cpu-share 0.85
--spec-type draft-mtp --spec-draft-n-max 1
-c 131072 -np 1 -fa on -ctk q8_0 -ctv q8_0
-t 5 -tb 4 -b 2048 -ub 512 --load-mode mmap --lazy-mode auto
```

The routed experts live in system RAM and llama.cpp keeps a cache of them on the GPU. With the standard model, the server reported a 66% expert cache hit rate on small batches. MTP accepted about 70% of draft tokens across the four short prompts.

**If you're close to the VRAM limit**, try `--moe-cache-mib 1408`. In a separate test with the Huihui Q4_K_M, going from 1,408 to 2,304 MiB took decode from 49.28 to 56.05 tok/s, but sampled VRAM use went from 7,301 to 7,961 MiB. That's a tight fit if you also use the card for your display.

I put the [full preset, exact model hashes, benchmark script and raw timings on GitHub](https://github.com/cole-maxwell1/qwen4-8gb-llamacpp). There's also a Windows vs. WSL2 comparison. These are single-stream throughput measurements, with one run per depth. I didn't score the generated code.

Anyone else running this on an 8 GB card with DDR4? I'd be interested in your CPU, RAM speed, expert cache size and MTP acceptance, especially if you've tried the same prompts.
