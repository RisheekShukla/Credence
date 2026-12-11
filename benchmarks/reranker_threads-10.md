# Reranker benchmark (torch threads = 10)

Machine: Intel64 Family 6 Model 154 Stepping 4, GenuineIntel, 10 cores / 12 threads, 15.7 GB RAM (1.5 GB free at start). Windows-11-10.0.26200-SP0

Model: `cross-encoder/ms-marco-MiniLM-L-6-v2` revision `233902d25c440f23af6f7d6e94d2946bac0bee0a` (verified: True), fingerprint `f9a2ce733f1d451644ab5637e897e274b0a2251d02360605d3b796e996aa8e3f`, output `raw_logit`, 512 tokens per pair (3 special), query budget 508. Libraries: python 3.12.0, sentence-transformers 6.3.0, transformers 5.24.1, tokenizers 0.23.3, torch 2.15.0, huggingface-hub 2.5.0, numpy 2.5.5.

## Load (cold process)

| Step | Value |
|---|---|
| Import torch + transformers | 3.37 s |
| Resolve cached snapshot | 0.0 s |
| Fingerprint model files (SHA-256) | 0.09 s |
| Load + verify model (`from_dir`, incl. probe forward pass) | 3.06 s |
| First `score` after load (1 short pair) | 7.4 ms |
| Import + load again in the benchmark process | 4.08 s |

## Memory

| Point | RSS |
|---|---|
| Python start (cold process) | 18.1 MB |
| After imports | 216.7 MB |
| After model load | 462.3 MB |
| Peak (working set, cold process) | 462.7 MB |
| Model delta in the benchmark process (torch already imported) | 411.6 MB |
| Peak of the full benchmark process | 671.5 MB |

## Latency per pool size (400-token passages, query 13 tokens)

| Pool | Batch | Batches | Pair tokens | Truncated | Runs | Median ms | p95 ms | ms / pair | Pairs/s |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 16 | 1 | 416 | 0 | 20 | 51.17 | 90.1 | 51.2 | 19.5 |
| 10 | 16 | 1 | 416 | 0 | 8 | 733.18 | 1285.5 | 73.3 | 13.6 |
| 20 | 16 | 2 | 416 | 0 | 6 | 1971.53 | 2150.71 | 98.6 | 10.1 |
| 50 | 16 | 4 | 416 | 0 | 4 | 3942.7 | 4461.63 | 78.9 | 12.7 |
| 100 | 16 | 7 | 416 | 0 | 3 | 8489.13 | 9585.01 | 84.9 | 11.8 |

Method: 2 warm-up runs, then the timed runs above through `RerankerModel.score (tokenize + parity checks + mini-batched forward + validation)`; median/p95 over the timed runs only. The embedding model is not loaded here, so the memory figures are the reranker's alone; in the service both models share one process and one inference gate (one forward pass at a time).
