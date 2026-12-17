# RTX 3070 results, December 16–17, 2026

All 10 trials on one desktop, in run order. Each row is a single trial. The first six compare [Windows and WSL2](windows-vs-wsl.md); the last four compare [weights and expert cache sizes](quantization-comparison.md). The `HH UD` rows used the retired, split Huihui UD-Q4_K_M. `HH` means the newer single-file Huihui Q4_K_M. `Std` is the unmodified LM Studio Community Q4_K_M.

| Run (date/time) | Platform / profile | Model | Expert MiB | Prefill | Mean decode | Max sampled GPU MiB |
|---|---|---|---:|---:|---:|---:|
| 16 / 162118 | Windows matched | HH UD | 1408 | 286.8 | 40.35 | 7887 |
| 16 / 162343 | Windows matched | Std | 2304 | 367.0 | 55.82 | 7936 |
| 16 / 163144 | Windows low-I/O | HH UD | 1408 | 350.4 | 43.64 | 7898 |
| 16 / 163950 | Windows low-I/O | Std | 2304 | 372.6 | 56.29 | 7955 |
| 16 / 164718 | WSL2 matched | HH UD | 1408 | 295.3 | 41.42 | 7856 |
| 16 / 164912 | WSL2 matched | Std | 2304 | 325.9 | 51.00 | 7954 |
| 17 / 084611 | Windows low-I/O | HH | 2304 | 356.6 | 56.05 | 7961 |
| 17 / 085341 | Windows low-I/O | HH | 1408 | 363.4 | 49.28 | 7301 |
| 17 / 085458 | Windows low-I/O | HH UD | 1408 | 296.9 | 40.29 | 7934 |
| 17 / 085650 | Windows low-I/O | Std | 2304 | 361.5 | 54.48 | 7936 |

Rates in tokens/s. Prefill is the uncached 4,209-token `chat3` request. Decode is the arithmetic mean of `timings.predicted_per_second` for `chat0` to `chat3`. Load, probes, warmup, vision and depth tests are excluded from that mean. VRAM is sampled after requests with `nvidia-smi` and includes other GPU users. Brief peaks may be missed.

## All long-context runs

Each cell is decode tokens/s for 256 output tokens. Column headings are actual input token counts including chat formatting. The same documentation prefix grew across the four requests, with prompt caching enabled. The other five trials stopped after the short suite.

| Run | 32,059 | 65,595 | 98,363 | 126,059 |
|---|---:|---:|---:|---:|
| Windows matched Std, 162343 | 57.10 | 59.82 | 56.52 | 59.51 |
| Windows low-I/O HH UD, 163144 | 47.83 | 46.00 | 48.64 | 48.19 |
| Windows low-I/O Std, 163950 | 63.55 | 59.89 | 56.66 | 60.59 |
| WSL2 matched Std, 164912 | 54.50 | 52.02 | 51.91 | 51.21 |
| Windows low-I/O HH, 084611 | 56.89 | 50.88 | 56.73 | 56.05 |

For example, at 126,059 tokens in run `163950`, the draft head got 118 of 137 proposals accepted. On that run's four short samples it got 418 of 599. Different draft acceptance rates can change decode speed even at the same context size.

## How to read the data

The [JSONL file](raw-results.jsonl) has 120 records exported from the original measurements. Model labels were normalized because one server alias was later reused. Records keep measured timings and usage, disk deltas, memory samples and the two digit-reading answers. Host configuration, full system counters and server logs are omitted.

1. `load`: wall time from load request through the router reporting ready. File-system caches weren't flushed.
2. `probe1`, `probe2`: identical uncached 1,413-token inputs with 128 tokens generated. `warmup`: 96 output tokens on the Python prompt.
3. `chat0`–`chat3`: MoE explanation, Python LRU cache with TTL, travel writing, and a server manual excerpt. Actual input lengths: 58, 54, 53 and 4,209. Seed 42, one non-streaming request at a time, `cache_prompt=false`, 256 tokens generated each.
4. `ocr7426`, `ocr3682`: two PNGs with thinking off and temperature zero. Both numbers were read correctly in all trials. No other answer quality was scored.
5. `depth*`: optional progressive document test. `usage.prompt_tokens` includes the reused prefix. `timings.cache_n` counts reused tokens and `timings.prompt_n` newly processed tokens. `seconds` is the wall time for the full HTTP request.

The [portable replay](../scripts/benchmark.py) uses the same prompts and settings with a dedicated localhost router. It writes the timing and usage fields; the original Windows machine's system counters are not required. For a comparable run use the [pinned checkout and weights](../README.md#reproduce-on-windows).

To recalculate the four-prompt means from the repository root:

```python
import json
from collections import defaultdict
from statistics import mean

rates = defaultdict(list)
with open("benchmarks/raw-results.jsonl", encoding="utf8") as rows:
    for row in map(json.loads, rows):
        if row["label"].startswith("chat"):
            rates[row["run"]].append(row["timings"]["predicted_per_second"])
for run, values in rates.items():
    assert len(values) == 4
    print(run, f"{mean(values):.2f} tok/s")
```
