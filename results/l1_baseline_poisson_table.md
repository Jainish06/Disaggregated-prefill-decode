# Benchmark results

Latencies in ms. MFU/MBU are over each worker's busy time; baseline numbers are the shared GPU's prefill / decode phases.

| Config        |   GPUs |   Load |   TTFT p50 |   TTFT p95 |   TPOT p50 |   ITL p95 |   tok/s |   tok/s/GPU | SLO   |   Goodput/GPU |   Prefill MFU% |   Decode MBU% |   Prefill B |   Decode B |   KV wait p95 |
|---------------|--------|--------|------------|------------|------------|-----------|---------|-------------|-------|---------------|----------------|---------------|-------------|------------|---------------|
| baseline_1gpu |      1 |      1 |       36   |       48.8 |       19.8 |      20.9 |    68   |        68   | 100%  |          1.13 |           26.7 |          38.8 |         1   |        1.7 |             0 |
| baseline_1gpu |      1 |      2 |       34.4 |       50.3 |       20.5 |      26.4 |   135.3 |       135.3 | 100%  |          2.18 |           26.9 |          37.9 |         1   |        2.9 |             0 |
| baseline_1gpu |      1 |      4 |       40.1 |       78.9 |       22.1 |      41.2 |   222.8 |       222.8 | 100%  |          3.93 |           26   |          37.3 |         1.1 |        4.9 |             0 |
| baseline_1gpu |      1 |      8 |       40.2 |       88.4 |       26   |      54.3 |   446.6 |       446.6 | 100%  |          7.34 |           25.1 |          38.5 |         1.1 |       11.3 |             0 |
| baseline_1gpu |      1 |     16 |       85.6 |      713.3 |       55.4 |     179.8 |   848.3 |       848.3 | 5%    |          0.63 |           21   |          40.5 |         1.5 |       42   |             0 |
