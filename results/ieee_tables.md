# VeriMed-RAG IEEE Tables & Statistical Summary

## Table I: Main Generation Results (`n=40`, Test Split)

| system | n | correctness | correctness_ci | unsupported_common_pool_rate | unsupported_common_pool_rate_ci | common_pool_support_rate | common_pool_support_rate_ci | contradicted_rate_auto | contradicted_rate_auto_ci | answer_sentences | answer_sentences_ci | latency_s | latency_s_ci | llm_calls | llm_calls_ci | loops | loops_ci | retrieved_faithfulness | retrieved_faithfulness_ci | unsupported_retrieved_rate | unsupported_retrieved_rate_ci | citation_accuracy | citation_accuracy_ci |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M1 | 40 | 0.775 | [0.700, 0.850] | 0.863 | [0.805, 0.915] | 0.138 | [0.085, 0.195] | 0.128 | [0.072, 0.190] | 4.875 | [4.775, 4.975] | 8.45 | [7.981, 9.027] | 1.0 | [1.000, 1.000] | 0.0 | [0.000, 0.000] |  |  |  |  |  |  |
| M2 | 40 | 0.787 | [0.713, 0.863] | 0.593 | [0.498, 0.676] | 0.407 | [0.324, 0.502] | 0.173 | [0.100, 0.255] | 4.375 | [3.900, 4.900] | 10.382 | [9.534, 11.289] | 1.0 | [1.000, 1.000] | 0.0 | [0.000, 0.000] | 0.344 | [0.264, 0.430] | 0.656 | [0.570, 0.736] | 0.359 | [0.256, 0.468] |
| M3 | 40 | 0.762 | [0.675, 0.838] | 0.707 | [0.620, 0.785] | 0.293 | [0.215, 0.380] | 0.308 | [0.208, 0.414] | 4.0 | [3.475, 4.501] | 9.767 | [8.897, 10.687] | 1.0 | [1.000, 1.000] | 0.0 | [0.000, 0.000] | 0.259 | [0.178, 0.344] | 0.741 | [0.656, 0.822] | 0.227 | [0.149, 0.311] |
| M4 | 40 | 0.787 | [0.713, 0.863] | 0.607 | [0.511, 0.690] | 0.393 | [0.310, 0.489] | 0.199 | [0.119, 0.289] | 4.325 | [3.900, 4.725] | 17.841 | [15.314, 20.685] | 2.275 | [2.075, 2.500] | 0.15 | [0.050, 0.275] | 0.335 | [0.252, 0.427] | 0.665 | [0.573, 0.748] | 0.333 | [0.232, 0.442] |
| M5 | 40 | 0.75 | [0.662, 0.838] | 0.205 | [0.143, 0.276] | 0.795 | [0.724, 0.857] | 0.106 | [0.058, 0.172] | 5.4 | [4.750, 6.050] | 79.73 | [65.798, 94.110] | 7.95 | [6.549, 9.401] | 1.6 | [1.400, 1.775] | 0.754 | [0.684, 0.817] | 0.246 | [0.183, 0.316] | 0.773 | [0.714, 0.830] |
| M6 | 40 | 0.725 | [0.650, 0.800] | 0.299 | [0.195, 0.408] | 0.701 | [0.592, 0.805] | 0.151 | [0.071, 0.247] | 4.175 | [3.400, 5.026] | 76.995 | [64.107, 90.667] | 7.9 | [6.699, 9.175] | 1.775 | [1.600, 1.925] | 0.688 | [0.576, 0.790] | 0.312 | [0.210, 0.424] | 0.726 | [0.622, 0.817] |

## Table II: Retrieval Benchmark (`n=79`, Deduplicated PMIDs)

| retriever | P@1 | R@1 | HitRate@1 | MRR@1 | NDCG@1 | P@3 | R@3 | HitRate@3 | MRR@3 | NDCG@3 | P@5 | R@5 | HitRate@5 | MRR@5 | NDCG@5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R1 (BM25) | 0.8354 | 0.8354 | 0.8354 | 0.8354 | 0.8354 | 0.2911 | 0.8734 | 0.8734 | 0.8544 | 0.8594 | 0.1823 | 0.9114 | 0.9114 | 0.8639 | 0.8758 |
| R2 (Dense FAISS) | 0.8354 | 0.8354 | 0.8354 | 0.8354 | 0.8354 | 0.308 | 0.9241 | 0.9241 | 0.8797 | 0.8913 | 0.1924 | 0.962 | 0.962 | 0.8886 | 0.9071 |
| R3 (Hybrid RRF) | 0.8734 | 0.8734 | 0.8734 | 0.8734 | 0.8734 | 0.3165 | 0.9494 | 0.9494 | 0.9072 | 0.918 | 0.1924 | 0.962 | 0.962 | 0.9097 | 0.9229 |

## Table III: Evidence Hierarchy & Claim Survival Profile

| system | n | fallbacks | fallback_rate | gold@5 | mean_latency_s | mean_llm_calls | mean_total_claims | mean_kept_claims | claim_survival_rate | guideline | systematic_review | rct | observational | review | other | high_evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M1 | 40 | 1 | 0.025 |  | 8.45 | 1.0 |  |  |  |  |  |  |  |  |  |  |
| M2 | 40 | 0 | 0.0 | 0.975 | 10.38 | 1.0 |  |  |  | 0.255 | 0.155 | 0.14 | 0.16 | 0.235 | 0.055 | 0.41 |
| M3 | 40 | 0 | 0.0 | 0.875 | 9.77 | 1.0 |  |  |  | 0.435 | 0.31 | 0.125 | 0.07 | 0.04 | 0.02 | 0.745 |
| M4 | 40 | 0 | 0.0 | 0.975 | 17.84 | 2.27 |  |  |  | 0.255 | 0.155 | 0.14 | 0.16 | 0.235 | 0.055 | 0.41 |
| M5 | 40 | 1 | 0.025 | 0.975 | 79.73 | 7.95 | 8.6 | 5.38 | 0.625 | 0.255 | 0.155 | 0.14 | 0.16 | 0.235 | 0.055 | 0.41 |
| M6 | 40 | 2 | 0.05 | 0.875 | 77.0 | 7.9 | 7.17 | 4.1 | 0.571 | 0.435 | 0.31 | 0.125 | 0.07 | 0.04 | 0.02 | 0.745 |

## Table IV: Paired Wilcoxon Signed-Rank Significance Tests

| comparison | metric | n_pairs | mean_a | mean_b | mean_diff | rank_biserial_r | wilcoxon_stat | p_value | significant_0_05 | hypothesis | p_holm | significant_holm_0_05 | p_holm_all | significant_holm_all_0_05 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M5 vs M2 | retrieved_faithfulness | 40 | 0.7536 | 0.3438 | 0.4099 | 0.935 | 23.0 | 1e-06 | True | Claim verification vs Standard RAG | 6e-06 | True | 3e-05 | True |
| M5 vs M2 | unsupported_common_pool_rate | 40 | 0.2047 | 0.5933 | -0.3886 | -0.894 | 41.5 | 1e-06 | True | Claim verification vs Standard RAG | 6e-06 | True | 3e-05 | True |
| M5 vs M2 | citation_accuracy | 39 | 0.7728 | 0.3679 | 0.4049 | 0.892 | 34.0 | 4e-06 | True | Claim verification vs Standard RAG | 2e-05 | True | 0.0001 | True |
| M5 vs M2 | correctness | 40 | 0.75 | 0.7875 | -0.0375 | -0.231 | 30.0 | 0.438578 | False | Claim verification vs Standard RAG | 1.0 | False | 1.0 | False |
| M5 vs M2 | answer_sentences | 40 | 5.4 | 4.375 | 1.025 | 0.6 | 87.0 | 0.004357 | True | Claim verification vs Standard RAG | 0.021785 | True | 0.074069 | False |
| M6 vs M2 | retrieved_faithfulness | 40 | 0.6882 | 0.3438 | 0.3444 | 0.744 | 95.0 | 6.4e-05 | True | Full VeriMed vs Standard RAG | 0.000192 | True | 0.001344 | True |
| M6 vs M2 | unsupported_common_pool_rate | 40 | 0.2993 | 0.5933 | -0.2941 | -0.641 | 133.0 | 0.000569 | True | Full VeriMed vs Standard RAG | 0.001707 | True | 0.010811 | True |
| M6 vs M2 | citation_accuracy | 38 | 0.7258 | 0.3579 | 0.3679 | 0.733 | 84.0 | 0.000151 | True | Full VeriMed vs Standard RAG | 0.000453 | True | 0.00302 | True |
| M6 vs M2 | correctness | 40 | 0.725 | 0.7875 | -0.0625 | -0.385 | 24.0 | 0.196706 | False | Full VeriMed vs Standard RAG | 1.0 | False | 1.0 | False |
| M6 vs M2 | answer_sentences | 40 | 4.175 | 4.375 | -0.2 | -0.106 | 236.0 | 0.597494 | False | Full VeriMed vs Standard RAG | 1.0 | False | 1.0 | False |
| M6 vs M3 | retrieved_faithfulness | 40 | 0.6882 | 0.2594 | 0.4288 | 0.85 | 50.0 | 8e-06 | True | Claim verification on top of Evidence Agent | 3.2e-05 | True | 0.000192 | True |
| M6 vs M3 | unsupported_common_pool_rate | 40 | 0.2993 | 0.7067 | -0.4074 | -0.838 | 54.0 | 1.1e-05 | True | Claim verification on top of Evidence Agent | 4.4e-05 | True | 0.000242 | True |
| M6 vs M3 | citation_accuracy | 37 | 0.7184 | 0.2333 | 0.4851 | 0.859 | 44.5 | 9e-06 | True | Claim verification on top of Evidence Agent | 3.6e-05 | True | 0.000207 | True |
| M6 vs M3 | correctness | 40 | 0.725 | 0.7625 | -0.0375 | -0.273 | 24.0 | 0.365712 | False | Claim verification on top of Evidence Agent | 1.0 | False | 1.0 | False |
| M6 vs M3 | answer_sentences | 40 | 4.175 | 4.0 | 0.175 | 0.076 | 275.0 | 0.697081 | False | Claim verification on top of Evidence Agent | 1.0 | False | 1.0 | False |
| M5 vs M4 | retrieved_faithfulness | 40 | 0.7536 | 0.3354 | 0.4182 | 0.907 | 34.5 | 1e-06 | True | Claim-level vs Answer-level verification | 6e-06 | True | 3e-05 | True |
| M5 vs M4 | unsupported_common_pool_rate | 40 | 0.2047 | 0.6067 | -0.4019 | -0.882 | 46.0 | 2e-06 | True | Claim-level vs Answer-level verification | 1e-05 | True | 5.2e-05 | True |
| M5 vs M4 | citation_accuracy | 39 | 0.7728 | 0.3415 | 0.4314 | 0.919 | 28.5 | 1e-06 | True | Claim-level vs Answer-level verification | 6e-06 | True | 3e-05 | True |
| M5 vs M4 | correctness | 40 | 0.75 | 0.7875 | -0.0375 | -0.231 | 30.0 | 0.438578 | False | Claim-level vs Answer-level verification | 1.0 | False | 1.0 | False |
| M5 vs M4 | answer_sentences | 40 | 5.4 | 4.325 | 1.075 | 0.677 | 65.5 | 0.001525 | True | Claim-level vs Answer-level verification | 0.00915 | True | 0.02745 | True |
| M4 vs M2 | retrieved_faithfulness | 40 | 0.3354 | 0.3438 | -0.0083 | -0.136 | 28.5 | 0.688353 | False | Answer-level critique vs Standard RAG | 0.688353 | False | 1.0 | False |
| M4 vs M2 | unsupported_common_pool_rate | 40 | 0.6067 | 0.5933 | 0.0133 | 0.179 | 32.0 | 0.581316 | False | Answer-level critique vs Standard RAG | 0.581316 | False | 1.0 | False |
| M4 vs M2 | citation_accuracy | 40 | 0.3329 | 0.3588 | -0.0258 | -0.321 | 26.5 | 0.326427 | False | Answer-level critique vs Standard RAG | 0.326427 | False | 1.0 | False |
| M4 vs M2 | correctness | 40 | 0.7875 | 0.7875 | 0.0 | 0.0 | 1.5 | 1.0 | False | Answer-level critique vs Standard RAG | 1.0 | False | 1.0 | False |
| M4 vs M2 | answer_sentences | 40 | 4.325 | 4.375 | -0.05 | 0.0 | 14.0 | 1.0 | False | Answer-level critique vs Standard RAG | 1.0 | False | 1.0 | False |
| M3 vs M2 | retrieved_faithfulness | 40 | 0.2594 | 0.3438 | -0.0844 | -0.359 | 139.5 | 0.091527 | False | Tuned Evidence Agent vs Standard RAG | 0.183054 | False | 1.0 | False |
| M3 vs M2 | unsupported_common_pool_rate | 40 | 0.7067 | 0.5933 | 0.1133 | 0.407 | 156.5 | 0.04424 | True | Tuned Evidence Agent vs Standard RAG | 0.08848 | False | 0.70784 | False |
| M3 vs M2 | citation_accuracy | 38 | 0.2272 | 0.3382 | -0.111 | -0.43 | 85.5 | 0.065062 | False | Tuned Evidence Agent vs Standard RAG | 0.130124 | False | 0.97593 | False |
| M3 vs M2 | correctness | 40 | 0.7625 | 0.7875 | -0.025 | -0.143 | 39.0 | 0.617075 | False | Tuned Evidence Agent vs Standard RAG | 1.0 | False | 1.0 | False |
| M3 vs M2 | answer_sentences | 40 | 4.0 | 4.375 | -0.375 | -0.235 | 144.5 | 0.275409 | False | Tuned Evidence Agent vs Standard RAG | 1.0 | False | 1.0 | False |

## Table V: Ablation Runs (`_v1` Whole-Passage NLI & `_b030` Untuned Weights)

| variant | n | fallbacks | fallback_rate | gold@5 | mean_latency_s | mean_llm_calls | mean_total_claims | mean_kept_claims | claim_survival_rate | guideline | systematic_review | rct | observational | review | other | high_evidence | unsupported_rate | citation_accuracy | answer_sentences |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M3_b030_v1 | 40 | 0 | 0.0 | 0.6 | 9.8 | 1.0 |  |  |  | 0.56 | 0.32 | 0.07 | 0.035 | 0.01 | 0.005 | 0.88 | 0.709 | 0.277 | 3.925 |
| M3_b030_run2 | 40 | 0 | 0.0 | 0.6 | 9.74 | 1.0 |  |  |  | 0.56 | 0.32 | 0.07 | 0.035 | 0.01 | 0.005 | 0.88 | 0.703 | 0.278 | 3.825 |
| M3_tuned_b015 | 40 | 0 | 0.0 | 0.875 | 9.77 | 1.0 |  |  |  | 0.435 | 0.31 | 0.125 | 0.07 | 0.04 | 0.02 | 0.745 | 0.707 | 0.227 | 4.0 |
| M5_v1_whole | 40 | 2 | 0.05 | 0.975 | 119.29 | 11.28 | 7.95 | 3.9 | 0.491 | 0.255 | 0.155 | 0.14 | 0.16 | 0.235 | 0.055 | 0.41 | 0.274 | 0.576 | 4.025 |
| M5_v2_window | 40 | 1 | 0.025 | 0.975 | 79.73 | 7.95 | 8.6 | 5.38 | 0.625 | 0.255 | 0.155 | 0.14 | 0.16 | 0.235 | 0.055 | 0.41 | 0.205 | 0.773 | 5.4 |
| M6_v1_whole_b030 | 40 | 7 | 0.175 | 0.6 | 78.44 | 9.7 | 7.15 | 2.92 | 0.409 | 0.56 | 0.32 | 0.07 | 0.035 | 0.01 | 0.005 | 0.88 | 0.278 | 0.723 | 3.125 |
| M6_v2_b030 | 40 | 2 | 0.05 | 0.6 | 79.86 | 8.05 | 6.83 | 3.17 | 0.465 | 0.56 | 0.32 | 0.07 | 0.035 | 0.01 | 0.005 | 0.88 | 0.293 | 0.709 | 3.25 |
| M6_v2_b030_run2 | 40 | 2 | 0.05 | 0.6 | 67.32 | 7.62 | 6.97 | 3.52 | 0.505 | 0.56 | 0.32 | 0.07 | 0.035 | 0.01 | 0.005 | 0.88 | 0.266 | 0.736 | 3.6 |
| M6_v2_tuned_b015 | 40 | 2 | 0.05 | 0.875 | 77.0 | 7.9 | 7.17 | 4.1 | 0.571 | 0.435 | 0.31 | 0.125 | 0.07 | 0.04 | 0.02 | 0.745 | 0.299 | 0.726 | 4.175 |
| M7_strict_drop_v1 | 40 | 7 | 0.175 | 0.875 | 41.99 | 3.23 | 7.58 | 2.1 | 0.277 | 0.415 | 0.21 | 0.125 | 0.12 | 0.1 | 0.03 | 0.625 | 0.362 | 0.769 | 2.325 |

## Reproducibility Check (`M6_test_b030` vs `M6_test_b030_run2`)

- Common questions: `40`
- Exact top-5 context PMID sequence match: `1.0`
- Exact final answer string match: `0.9`
