# Router & generation evaluation

## hotpotqa_100 (n=100)

### Router labels (silver gold from LLM annotator)
- primary counts: {'RAG': 93, 'DIRECT': 6, 'CLARIFY': 1}; all-label counts: {0: 94, 1: 6, 3: 2}; annotation failures: 0

### Single-label router (idx)
- format valid 1.000, accuracy vs primary 0.940, in gold set 0.940
- macro P/R/F1 0.614/0.578/0.592

| label | P | R | F1 |
|---|---:|---:|---:|
| RAG | 0.958 | 0.978 | 0.968 |
| DIRECT | 0.500 | 0.333 | 0.400 |
| ACTION | 0.000 | 0.000 | 0.000 |
| CLARIFY | 1.000 | 1.000 | 1.000 |

### Multi-label router (idx list)
- format valid 1.000, set EM 0.940, avg labels pred 1.02 vs gold 1.02
- micro P/R/F1 0.941/0.941/0.941; macro P/R/F1 0.485/0.500/0.492

| label | P | R | F1 |
|---|---:|---:|---:|
| RAG | 0.940 | 1.000 | 0.969 |
| DIRECT | 0.000 | 0.000 | 0.000 |
| ACTION | 0.000 | 0.000 | 0.000 |
| CLARIFY | 1.000 | 1.000 | 1.000 |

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
- format valid 1.000, accuracy vs primary 0.970, in gold set 0.970
- macro P/R/F1 0.393/0.492/0.428

| label | P | R | F1 |
|---|---:|---:|---:|
| RAG | 1.000 | 0.969 | 0.984 |
| DIRECT | 0.571 | 1.000 | 0.727 |
| ACTION | 0.000 | 0.000 | 0.000 |
| CLARIFY | 0.000 | 0.000 | 0.000 |

### Multi-label router (idx list)
- format valid 1.000, set EM 0.970, avg labels pred 1.00 vs gold 1.00
- micro P/R/F1 0.970/0.970/0.970; macro P/R/F1 0.397/0.432/0.413

| label | P | R | F1 |
|---|---:|---:|---:|
| RAG | 0.989 | 0.979 | 0.984 |
| DIRECT | 0.600 | 0.750 | 0.667 |
| ACTION | 0.000 | 0.000 | 0.000 |
| CLARIFY | 0.000 | 0.000 | 0.000 |

### Generation (A = single-router specific, B = multi-router mixed, C = no-router all-in-one)
| method | direct mean score (1-5) | share ≥4 | listwise mean rank (1=best) | 1st-place rate | avg words | judge fail | gen err |
|---|---:|---:|---:|---:|---:|---:|---:|
| A_single_specific | 4.38 | 0.78 | 2.08 | 0.32 | 26.6 | 0 | 0 |
| B_multi_mixed | 4.39 | 0.80 | 1.94 | 0.31 | 26.3 | 0 | 0 |
| C_no_router_all | 4.37 | 0.79 | 1.98 | 0.37 | 25.3 | 0 | 0 |

Fallbacks: {'A_router_invalid': 0, 'B_router_invalid_or_empty': 0, 'listwise_unparsed': 0}

## aug_direct (n=50)

### Router labels (silver gold from LLM annotator)
- primary counts: {'DIRECT': 50}; all-label counts: {1: 50}; annotation failures: 0

### Single-label router (idx)
- format valid 1.000, accuracy vs primary 1.000, in gold set 1.000
- macro P/R/F1 0.250/0.250/0.250

| label | P | R | F1 |
|---|---:|---:|---:|
| RAG | 0.000 | 0.000 | 0.000 |
| DIRECT | 1.000 | 1.000 | 1.000 |
| ACTION | 0.000 | 0.000 | 0.000 |
| CLARIFY | 0.000 | 0.000 | 0.000 |

### Multi-label router (idx list)
- format valid 1.000, set EM 1.000, avg labels pred 1.00 vs gold 1.00
- micro P/R/F1 1.000/1.000/1.000; macro P/R/F1 0.250/0.250/0.250

| label | P | R | F1 |
|---|---:|---:|---:|
| RAG | 0.000 | 0.000 | 0.000 |
| DIRECT | 1.000 | 1.000 | 1.000 |
| ACTION | 0.000 | 0.000 | 0.000 |
| CLARIFY | 0.000 | 0.000 | 0.000 |

### Generation (A = single-router specific, B = multi-router mixed, C = no-router all-in-one)
| method | direct mean score (1-5) | share ≥4 | listwise mean rank (1=best) | 1st-place rate | avg words | judge fail | gen err |
|---|---:|---:|---:|---:|---:|---:|---:|
| A_single_specific | 4.64 | 0.90 | 1.78 | 0.42 | 12.0 | 0 | 0 |
| B_multi_mixed | 4.70 | 0.92 | 1.74 | 0.40 | 11.9 | 0 | 0 |
| C_no_router_all | 2.60 | 0.40 | 2.48 | 0.18 | 9.9 | 0 | 0 |

Fallbacks: {'A_router_invalid': 0, 'B_router_invalid_or_empty': 0, 'listwise_unparsed': 0}

## aug_action (n=50)

### Router labels (silver gold from LLM annotator)
- primary counts: {'ACTION': 50}; all-label counts: {2: 50}; annotation failures: 0

### Single-label router (idx)
- format valid 1.000, accuracy vs primary 0.800, in gold set 0.800
- macro P/R/F1 0.250/0.200/0.222

| label | P | R | F1 |
|---|---:|---:|---:|
| RAG | 0.000 | 0.000 | 0.000 |
| DIRECT | 0.000 | 0.000 | 0.000 |
| ACTION | 1.000 | 0.800 | 0.889 |
| CLARIFY | 0.000 | 0.000 | 0.000 |

### Multi-label router (idx list)
- format valid 1.000, set EM 0.080, avg labels pred 1.92 vs gold 1.00
- micro P/R/F1 0.521/1.000/0.685; macro P/R/F1 0.250/0.250/0.250

| label | P | R | F1 |
|---|---:|---:|---:|
| RAG | 0.000 | 0.000 | 0.000 |
| DIRECT | 0.000 | 0.000 | 0.000 |
| ACTION | 1.000 | 1.000 | 1.000 |
| CLARIFY | 0.000 | 0.000 | 0.000 |

### Generation (A = single-router specific, B = multi-router mixed, C = no-router all-in-one)
| method | direct mean score (1-5) | share ≥4 | listwise mean rank (1=best) | 1st-place rate | avg words | judge fail | gen err |
|---|---:|---:|---:|---:|---:|---:|---:|
| A_single_specific | 4.78 | 0.92 | 1.72 | 0.52 | 33.5 | 0 | 0 |
| B_multi_mixed | 4.74 | 0.94 | 1.82 | 0.38 | 36.4 | 0 | 0 |
| C_no_router_all | 4.46 | 0.84 | 2.46 | 0.10 | 30.5 | 0 | 0 |

Fallbacks: {'A_router_invalid': 0, 'B_router_invalid_or_empty': 0, 'listwise_unparsed': 0}

## aug_clarify (n=50)

### Router labels (silver gold from LLM annotator)
- primary counts: {'CLARIFY': 50}; all-label counts: {3: 50}; annotation failures: 0

### Single-label router (idx)
- format valid 1.000, accuracy vs primary 0.520, in gold set 0.520
- macro P/R/F1 0.250/0.130/0.171

| label | P | R | F1 |
|---|---:|---:|---:|
| RAG | 0.000 | 0.000 | 0.000 |
| DIRECT | 0.000 | 0.000 | 0.000 |
| ACTION | 0.000 | 0.000 | 0.000 |
| CLARIFY | 1.000 | 0.520 | 0.684 |

### Multi-label router (idx list)
- format valid 1.000, set EM 0.180, avg labels pred 1.34 vs gold 1.00
- micro P/R/F1 0.373/0.500/0.427; macro P/R/F1 0.250/0.125/0.167

| label | P | R | F1 |
|---|---:|---:|---:|
| RAG | 0.000 | 0.000 | 0.000 |
| DIRECT | 0.000 | 0.000 | 0.000 |
| ACTION | 0.000 | 0.000 | 0.000 |
| CLARIFY | 1.000 | 0.500 | 0.667 |

### Generation (A = single-router specific, B = multi-router mixed, C = no-router all-in-one)
| method | direct mean score (1-5) | share ≥4 | listwise mean rank (1=best) | 1st-place rate | avg words | judge fail | gen err |
|---|---:|---:|---:|---:|---:|---:|---:|
| A_single_specific | 3.82 | 0.52 | 1.66 | 0.50 | 17.1 | 0 | 0 |
| B_multi_mixed | 3.64 | 0.46 | 1.84 | 0.42 | 18.5 | 0 | 0 |
| C_no_router_all | 2.76 | 0.10 | 2.50 | 0.08 | 18.9 | 0 | 0 |

Fallbacks: {'A_router_invalid': 0, 'B_router_invalid_or_empty': 0, 'listwise_unparsed': 0}

## ALL (n=350)

### Router labels (silver gold from LLM annotator)
- primary counts: {'RAG': 189, 'DIRECT': 60, 'CLARIFY': 51, 'ACTION': 50}; all-label counts: {0: 190, 1: 60, 3: 52, 2: 50}; annotation failures: 0

### Single-label router (idx)
- format valid 1.000, accuracy vs primary 0.877, in gold set 0.877
- macro P/R/F1 0.931/0.809/0.848

| label | P | R | F1 |
|---|---:|---:|---:|
| RAG | 0.836 | 0.974 | 0.900 |
| DIRECT | 0.889 | 0.933 | 0.911 |
| ACTION | 1.000 | 0.800 | 0.889 |
| CLARIFY | 1.000 | 0.529 | 0.692 |

### Multi-label router (idx list)
- format valid 1.000, set EM 0.726, avg labels pred 1.19 vs gold 1.01
- micro P/R/F1 0.766/0.903/0.829; macro P/R/F1 0.867/0.848/0.831

| label | P | R | F1 |
|---|---:|---:|---:|
| RAG | 0.696 | 0.989 | 0.817 |
| DIRECT | 0.791 | 0.883 | 0.835 |
| ACTION | 0.980 | 1.000 | 0.990 |
| CLARIFY | 1.000 | 0.519 | 0.684 |

### Generation (A = single-router specific, B = multi-router mixed, C = no-router all-in-one)
| method | direct mean score (1-5) | share ≥4 | listwise mean rank (1=best) | 1st-place rate | avg words | judge fail | gen err |
|---|---:|---:|---:|---:|---:|---:|---:|
| A_single_specific | 4.48 | 0.82 | 1.87 | 0.40 | 20.8 | 0 | 0 |
| B_multi_mixed | 4.46 | 0.82 | 1.87 | 0.37 | 21.3 | 0 | 0 |
| C_no_router_all | 3.98 | 0.68 | 2.25 | 0.23 | 19.4 | 0 | 0 |

Fallbacks: {'A_router_invalid': 0, 'B_router_invalid_or_empty': 0, 'listwise_unparsed': 0}
