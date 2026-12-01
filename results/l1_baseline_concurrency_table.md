# Benchmark results

Latencies in ms. MFU/MBU are over each worker's busy time; baseline numbers are the shared GPU's prefill / decode phases.

| Config        |   GPUs |   Load |   TTFT p50 |   TTFT p95 |   TPOT p50 |   ITL p95 |   tok/s |   tok/s/GPU | SLO   |   Goodput/GPU |   Prefill MFU% |   Decode MBU% |   Prefill B |   Decode B |   KV wait p95 |
|---------------|--------|--------|------------|------------|------------|-----------|---------|-------------|-------|---------------|----------------|---------------|-------------|------------|---------------|
| baseline_1gpu |      1 |      1 |       25.9 |       31.6 |       17.3 |      18.3 |    57.1 |        57.1 | 100%  |          1    |           27.5 |          40.4 |         1   |        1   |             0 |
| baseline_1gpu |      1 |     10 |       86.2 |      449.6 |       23   |      40.1 |   359.7 |       359.7 | 78%   |          4.61 |           20.1 |          38.5 |         2   |        8.8 |             0 |
| baseline_1gpu |      1 |     25 |      369.1 |      997.4 |       32.1 |      87.4 |   611.2 |       611.2 | 46%   |          4.92 |           17.9 |          40.4 |         5.6 |       21.4 |             0 |
| baseline_1gpu |      1 |     50 |      477.1 |     1973.8 |       48   |     132.3 |   829.5 |       829.5 | 7%    |          0.98 |           17.3 |          43.4 |         5.9 |       42.5 |             0 |
