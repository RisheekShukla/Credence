# Embedding benchmark (torch threads = 4)

Machine: Intel64 Family 6 Model 154 Stepping 4, GenuineIntel, 10 cores / 12 threads, 15.7 GB RAM (2.5 GB free at start). Windows-11-10.0.26200-SP0

## Load

| Step | Value |
|---|---|
| Import torch + sentence-transformers (cold process) | 7.57 s |
| Resolve cached snapshot | 0.0 s |
| Fingerprint model files (SHA-256) | 0.17 s |
| Load + verify model (`from_dir`, incl. fingerprint) | 0.73 s |
| First inference after load | 23.6 ms |
| Import + load again in the benchmark process (2nd cold import) | 9.88 s |

## Memory (cold process)

| Point | RSS |
|---|---|
| Python start | 17.2 MB |
| After imports | 379.3 MB |
| After model load | 540.0 MB |
| Peak (working set) | 543.2 MB |
| Peak of the full benchmark process | 890.7 MB |

## Single query

25 tokens incl. instruction: median 22.28 ms, p95 34.67 ms (50 runs after 3 warm-up).

## Documents

| Input | Tokens/text | Batch | Runs | Median ms | p95 ms | Texts/s | Tokens/s |
|---|---|---|---|---|---|---|---|
| short | 16 | 1 | 30 | 21.01 | 27.43 | 47.6 | 762 |
| short | 16 | 8 | 15 | 59.27 | 65.26 | 135.0 | 2160 |
| short | 16 | 32 | 8 | 194.2 | 210.39 | 164.8 | 2636 |
| medium | 128 | 1 | 30 | 62.45 | 73.59 | 16.0 | 2050 |
| medium | 128 | 8 | 15 | 392.72 | 422.08 | 20.4 | 2607 |
| medium | 128 | 32 | 8 | 1647.13 | 1797.17 | 19.4 | 2487 |
| near_limit | 500 | 1 | 30 | 278.42 | 389.23 | 3.6 | 1796 |
| near_limit | 500 | 8 | 15 | 1917.89 | 2033.54 | 4.2 | 2086 |
| near_limit | 500 | 32 | 8 | 7849.06 | 8137.66 | 4.1 | 2038 |
