# Pipeline Performance Comparison

**Stage 1 Checkpoint:** Step 9600

**Stage 2 Checkpoint:** Step 60000

| Metric    |   Stage 1 (Retriever) | Stage 2 (Top-50 Reranked)   | Δ Improvement   | Δ %     |
|:----------|----------------------:|:----------------------------|:----------------|:--------|
| Recall@1  |                0.4566 | 0.6746                      | +0.2180         | +47.75% |
| Recall@3  |                0.604  | 0.7892                      | +0.1851         | +30.65% |
| Recall@5  |                0.6592 | 0.8115                      | +0.1523         | +23.10% |
| Recall@10 |                0.7184 | 0.8268                      | +0.1084         | +15.09% |
| Recall@20 |                0.777  | 0.8364                      | +0.0594         | +7.64%  |
| Recall@50 |                0.8392 | 0.8392                      | +0.0000         | +0.00%  |
| MRR       |                0.5501 | 0.8762                      | +0.3261         | +59.29% |
| Avg Rank  |              313.08   | N/A                         | N/A             | N/A     |