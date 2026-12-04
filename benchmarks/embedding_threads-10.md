# Embedding benchmark (torch threads = 10)

Machine: Intel64 Family 6 Model 154 Stepping 4, GenuineIntel, 10 cores / 12 threads, 15.7 GB RAM (2.0 GB free at start). Windows-11-10.0.26200-SP0

## Load

| Step | Value |
|---|---|
| Import torch + sentence-transformers (cold process) | 10.82 s |
| Resolve cached snapshot | 0.0 s |
| Fingerprint model files (SHA-256) | 0.15 s |
| Load + verify model (`from_dir`, incl. fingerprint) | 0.73 s |
| First inference after load | 21.5 ms |
| Import + load again in the benchmark process (2nd cold import) | 9.63 s |

## Memory (cold process)

| Point | RSS |
|---|---|
| Python start | 16.9 MB |
| After imports | 379.7 MB |
| After model load | 540.2 MB |
| Peak (working set) | 543.8 MB |
| Peak of the full benchmark process | 907.5 MB |

## Single query

25 tokens incl. instruction: median 18.34 ms, p95 54.83 ms (50 runs after 3 warm-up).

## Documents

| Input | Tokens/text | Batch | Runs | Median ms | p95 ms | Texts/s | Tokens/s |
|---|---|---|---|---|---|---|---|
| short | 16 | 1 | 30 | 15.84 | 43.24 | 63.1 | 1010 |
| short | 16 | 8 | 15 | 76.93 | 94.32 | 104.0 | 1664 |
| short | 16 | 32 | 8 | 169.22 | 196.5 | 189.1 | 3026 |
| medium | 128 | 1 | 30 | 64.91 | 82.77 | 15.4 | 1972 |
| medium | 128 | 8 | 15 | 301.11 | 565.55 | 26.6 | 3401 |
| medium | 128 | 32 | 8 | 1456.0 | 1877.57 | 22.0 | 2813 |
| near_limit | 500 | 1 | 30 | 216.2 | 447.15 | 4.6 | 2313 |
| near_limit | 500 | 8 | 15 | 2031.92 | 2596.97 | 3.9 | 1969 |
| near_limit | 500 | 32 | 8 | 8371.18 | 9184.35 | 3.8 | 1911 |
