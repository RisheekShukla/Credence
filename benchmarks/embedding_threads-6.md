# Embedding benchmark (torch threads = 6)

Machine: Intel64 Family 6 Model 154 Stepping 4, GenuineIntel, 10 cores / 12 threads, 15.7 GB RAM (2.2 GB free at start). Windows-11-10.0.26200-SP0

## Load

| Step | Value |
|---|---|
| Import torch + sentence-transformers (cold process) | 7.16 s |
| Resolve cached snapshot | 0.0 s |
| Fingerprint model files (SHA-256) | 0.15 s |
| Load + verify model (`from_dir`, incl. fingerprint) | 0.68 s |
| First inference after load | 21.4 ms |
| Import + load again in the benchmark process (2nd cold import) | 9.48 s |

## Memory (cold process)

| Point | RSS |
|---|---|
| Python start | 17.2 MB |
| After imports | 381.6 MB |
| After model load | 541.0 MB |
| Peak (working set) | 544.3 MB |
| Peak of the full benchmark process | 900.7 MB |

## Single query

25 tokens incl. instruction: median 19.58 ms, p95 44.86 ms (50 runs after 3 warm-up).

## Documents

| Input | Tokens/text | Batch | Runs | Median ms | p95 ms | Texts/s | Tokens/s |
|---|---|---|---|---|---|---|---|
| short | 16 | 1 | 30 | 14.84 | 16.51 | 67.4 | 1078 |
| short | 16 | 8 | 15 | 46.69 | 85.77 | 171.3 | 2741 |
| short | 16 | 32 | 8 | 146.32 | 172.29 | 218.7 | 3499 |
| medium | 128 | 1 | 30 | 46.6 | 83.93 | 21.5 | 2747 |
| medium | 128 | 8 | 15 | 306.5 | 395.44 | 26.1 | 3341 |
| medium | 128 | 32 | 8 | 1380.48 | 1394.96 | 23.2 | 2967 |
| near_limit | 500 | 1 | 30 | 204.94 | 216.41 | 4.9 | 2440 |
| near_limit | 500 | 8 | 15 | 1547.08 | 1578.12 | 5.2 | 2586 |
| near_limit | 500 | 32 | 8 | 6311.48 | 6556.12 | 5.1 | 2535 |
