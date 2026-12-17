# Native Windows vs. WSL2

December 16, standard Q4_K_M, same desktop and llama.cpp commit. The matched presets used an 8,192 MiB saved-prompt cache and 32 checkpoints. The [low-I/O preset](../configs/models.ini) used 512 MiB and eight. Both kept the same 131,072-token context, Q8_0 main KV, 2,304 MiB expert cache and one-token MTP draft.

| Setup | Load (s) | First probe (s) | Repeat (s) | Prefill (tok/s) | Mean decode (tok/s) | System drive read / write (MiB) | Model drive read (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| WSL2 matched | 46.39 | 49.53 | 6.86 | 325.9 | 51.00 | 44,711 / 4,843 | See system drive |
| Windows matched | 27.86 | 11.21 | 6.21 | 367.0 | 55.82 | 218 / 8 | 22,370 |
| Windows low-I/O | 27.55 | 11.46 | 6.17 | 372.6 | 56.29 | 218 / 5 | 22,093 |

Disk values sum the Windows logical-disk counter deltas during timed requests from load through OCR, excluding the long test. In the [raw data](raw-results.jsonl), `CRead`/`CWrite` are the system volume and `BRead`/`BWrite` the separate SSD volume. WSL2 used a virtual disk on the system volume; native Windows used the separate SSD.

The biggest difference was time to finish the first probe. Both repeat probes were much faster even with prompt reuse disabled. File caching, paging, run order and other applications can all affect this. The drive layout changed along with the OS, and these are machine-wide counters, so the data cannot establish a Windows-only performance advantage.

The smaller saved-prompt cache may require recomputing more tokens after switching conversations. The sequential workload here does not measure that tradeoff.
