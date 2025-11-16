# Query Outcome Analysis (Top-5 Standard)

**Total Queries:** 5018

| Category             |   Count | Percentage   | Description                                                          |
|:---------------------|--------:|:-------------|:---------------------------------------------------------------------|
| Success (Top-5)      |    4072 | 81.15%       | Correct answer in top-5 after reranking                              |
| Retriever Miss (>50) |     807 | 16.08%       | Correct answer not in top-50 retrieved passages                      |
| Reranker Failed      |     139 | 2.77%        | In top-50 but not in top-5 after reranking (includes 59 regressions) |
| └─ Regression        |      59 | 1.18%        | Was in top-5 initially, fell out after reranking                     |