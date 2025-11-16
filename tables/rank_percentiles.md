# Rank Percentile Analysis

Shows the rank distribution at different percentiles (lower is better).

| Percentile   |   Stage 1 (Retriever) |   Stage 2 (Reranked) |   Improvement | Description                           |
|:-------------|----------------------:|---------------------:|--------------:|:--------------------------------------|
| P25          |                     1 |                    1 |             0 | 25% of queries have rank ≤ this value |
| P50          |                     2 |                    1 |             1 | 50% of queries have rank ≤ this value |
| P75          |                    15 |                    2 |            13 | 75% of queries have rank ≤ this value |
| P90          |                    51 |                   51 |             0 | 90% of queries have rank ≤ this value |
| P95          |                    51 |                   51 |             0 | 95% of queries have rank ≤ this value |
| P99          |                    51 |                   51 |             0 | 99% of queries have rank ≤ this value |