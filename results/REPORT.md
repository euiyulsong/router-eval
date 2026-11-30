# Router & generation evaluation

## hotpotqa_100 (n=100)

### Router labels (silver gold from LLM annotator)
- primary counts: {'RAG': 93, 'DIRECT': 6, 'CLARIFY': 1}; all-label counts: {0: 94, 1: 6, 3: 2}; annotation failures: 0

### Single-label router (idx)
- format valid 1.000, accuracy vs primary 0.940, in gold set 0.940, macro F1 0.592

### Multi-label router (idx list)
- format valid 1.000, set EM 0.940, micro P/R/F1 0.941/0.941/0.941, macro F1 0.492, avg labels pred 1.02 vs gold 1.02

### Generation (A = single-router specific, B = multi-router mixed, C = no-router all-in-one)
| method | direct mean score (1-5) | share ≥4 | listwise mean rank (1=best) | 1st-place rate | avg words | judge fail | gen err |
|---|---:|---:|---:|---:|---:|---:|---:|
| A_single_specific | 4.68 | 0.92 | 1.90 | 0.36 | 14.9 | 0 | 0 |
| B_multi_mixed | 4.67 | 0.91 | 1.92 | 0.38 | 14.9 | 0 | 0 |
| C_no_router_all | 4.65 | 0.91 | 2.18 | 0.26 | 12.9 | 0 | 0 |

Fallbacks: {'A_router_invalid': 0, 'B_router_invalid_or_empty': 0, 'listwise_unparsed': 0}

## topiocqa_100 (n=100)

### Router labels (silver gold from LLM annotator)
- primary counts: {'RAG': 96, 'DIRECT': 4}; all-label counts: {0: 96, 1: 4}; annotation failures: 0

### Single-label router (idx)
- format valid 1.000, accuracy vs primary 0.970, in gold set 0.970, macro F1 0.428

### Multi-label router (idx list)
- format valid 1.000, set EM 0.970, micro P/R/F1 0.970/0.970/0.970, macro F1 0.413, avg labels pred 1.00 vs gold 1.00

### Generation (A = single-router specific, B = multi-router mixed, C = no-router all-in-one)
| method | direct mean score (1-5) | share ≥4 | listwise mean rank (1=best) | 1st-place rate | avg words | judge fail | gen err |
|---|---:|---:|---:|---:|---:|---:|---:|
| A_single_specific | 4.38 | 0.78 | 2.08 | 0.32 | 26.6 | 0 | 0 |
| B_multi_mixed | 4.39 | 0.80 | 1.94 | 0.31 | 26.3 | 0 | 0 |
| C_no_router_all | 4.37 | 0.79 | 1.98 | 0.37 | 25.3 | 0 | 0 |

Fallbacks: {'A_router_invalid': 0, 'B_router_invalid_or_empty': 0, 'listwise_unparsed': 0}

## ALL (n=200)

### Router labels (silver gold from LLM annotator)
- primary counts: {'RAG': 189, 'DIRECT': 10, 'CLARIFY': 1}; all-label counts: {0: 190, 1: 10, 3: 2}; annotation failures: 0

### Single-label router (idx)
- format valid 1.000, accuracy vs primary 0.955, in gold set 0.955, macro F1 0.637

### Multi-label router (idx list)
- format valid 1.000, set EM 0.955, micro P/R/F1 0.955/0.955/0.955, macro F1 0.594, avg labels pred 1.01 vs gold 1.01

### Generation (A = single-router specific, B = multi-router mixed, C = no-router all-in-one)
| method | direct mean score (1-5) | share ≥4 | listwise mean rank (1=best) | 1st-place rate | avg words | judge fail | gen err |
|---|---:|---:|---:|---:|---:|---:|---:|
| A_single_specific | 4.53 | 0.85 | 1.99 | 0.34 | 20.7 | 0 | 0 |
| B_multi_mixed | 4.53 | 0.85 | 1.93 | 0.34 | 20.6 | 0 | 0 |
| C_no_router_all | 4.51 | 0.85 | 2.08 | 0.32 | 19.1 | 0 | 0 |

Fallbacks: {'A_router_invalid': 0, 'B_router_invalid_or_empty': 0, 'listwise_unparsed': 0}
