# Why the exact Q4_K_M file mattered

On December 17, the smaller **32.77 GiB** split Huihui UD-Q4_K_M needed **3,008 MiB** for GPU model buffers. The **33.60 GiB** single-file Huihui Q4_K_M needed **2,096 MiB**. Those are model buffers alone, before expert cache, KV, compute buffers and desktop use.

| Qwen4-35B-A3B | Expert cache (MiB) | Draft KV | MTP accepted, 4 samples | Decode (tokens/s) |
|---|---:|---|---:|---:|
| Huihui Q4_K_M | 2304 | F16 | 419/599 | 56.05 |
| Huihui Q4_K_M | 1408 | F16 | 410/606 | 49.28 |
| Huihui UD-Q4_K_M | 1408 | Q8_0 | 392/625 | 40.29 |
| Standard Q4_K_M | 2304 | F16 | 418/599 | 54.48 |

The most useful comparison is the first two rows: same weights, same draft KV, different expert cache. The larger cache was **13.7% faster** in this test. Peak sampled GPU use rose from 7,301 to 7,961 MiB. Available physical memory fell as low as 231 MiB after a request in the larger-cache trial.

The change from the retired UD setup to the new 2,304 MiB setup was **39.1%**. That includes different weight layouts, cache sizes, draft KV and run conditions. It does not isolate a quantization effect. Splitting a file into shards by itself doesn't explain the difference.

The two single-file models had the same 912 tensor names, dimensions and data types, including one MTP layer. The small-batch expert hit rates from the server logs were 66.24% for Huihui (Dec 17), 66.18% for standard and 51.66% for UD (Dec 16 full runs, microbatches of eight or fewer). These rates are distinct from MTP acceptance and prompt cache reuse.

[Exact hashes](SHA256SUMS) · [Huihui source](https://huggingface.co/prithivMLmods/Huihui-Qwen4-35B-A3B-abliterated-GGUF/tree/cfec1546cbe6cf53727de94b01e33c160593a112) · [Per-run results](results.md)
