# VeriMed-RAG IEEE Tables & Statistical Summary

## Table I: Main Generation Results (`n=64`, Test Split)

| system | n | correctness | correctness_ci | unsupported_common_pool_rate | unsupported_common_pool_rate_ci | common_pool_support_rate | common_pool_support_rate_ci | contradicted_rate_auto | contradicted_rate_auto_ci | answer_sentences | answer_sentences_ci | latency_s | latency_s_ci | llm_calls | llm_calls_ci | loops | loops_ci | retrieved_faithfulness | retrieved_faithfulness_ci | unsupported_retrieved_rate | unsupported_retrieved_rate_ci | citation_accuracy | citation_accuracy_ci |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M1 | 64 | 0.734 | [0.672, 0.797] | 0.866 | [0.827, 0.905] | 0.134 | [0.095, 0.173] | 0.143 | [0.099, 0.190] | 4.828 | [4.688, 4.938] | 8.208 | [7.892, 8.606] | 1.0 | [1.000, 1.000] | 0.0 | [0.000, 0.000] |  |  |  |  |  |  |
| M2 | 64 | 0.781 | [0.719, 0.836] | 0.592 | [0.526, 0.653] | 0.408 | [0.347, 0.474] | 0.207 | [0.146, 0.270] | 4.359 | [4.000, 4.734] | 10.319 | [9.615, 11.079] | 1.0 | [1.000, 1.000] | 0.0 | [0.000, 0.000] | 0.354 | [0.298, 0.416] | 0.646 | [0.584, 0.702] | 0.33 | [0.259, 0.411] |
| M3 | 64 | 0.766 | [0.703, 0.828] | 0.64 | [0.571, 0.712] | 0.36 | [0.288, 0.429] | 0.266 | [0.189, 0.346] | 4.0 | [3.594, 4.438] | 9.839 | [9.177, 10.593] | 1.0 | [1.000, 1.000] | 0.0 | [0.000, 0.000] | 0.325 | [0.255, 0.394] | 0.675 | [0.606, 0.745] | 0.272 | [0.195, 0.352] |
| M4 | 64 | 0.781 | [0.719, 0.844] | 0.604 | [0.534, 0.668] | 0.396 | [0.332, 0.466] | 0.226 | [0.159, 0.295] | 4.266 | [3.938, 4.578] | 17.21 | [15.365, 19.342] | 2.25 | [2.094, 2.438] | 0.141 | [0.047, 0.250] | 0.336 | [0.276, 0.404] | 0.664 | [0.596, 0.724] | 0.315 | [0.243, 0.395] |
| M5 | 64 | 0.742 | [0.672, 0.812] | 0.182 | [0.135, 0.236] | 0.818 | [0.764, 0.865] | 0.095 | [0.055, 0.142] | 4.766 | [4.266, 5.281] | 77.284 | [67.427, 87.111] | 7.875 | [6.906, 8.875] | 1.688 | [1.547, 1.813] | 0.781 | [0.725, 0.832] | 0.219 | [0.168, 0.275] | 0.805 | [0.758, 0.852] |
| M6 | 64 | 0.688 | [0.617, 0.758] | 0.215 | [0.145, 0.288] | 0.785 | [0.712, 0.855] | 0.108 | [0.056, 0.171] | 4.109 | [3.531, 4.703] | 72.722 | [62.802, 82.680] | 7.734 | [6.734, 8.781] | 1.656 | [1.500, 1.797] | 0.77 | [0.696, 0.838] | 0.23 | [0.162, 0.304] | 0.797 | [0.729, 0.865] |
| M7 | 64 | 0.633 | [0.562, 0.703] | 0.341 | [0.248, 0.439] | 0.659 | [0.561, 0.752] | 0.191 | [0.105, 0.291] | 3.047 | [2.547, 3.594] | 88.425 | [65.842, 119.070] | 7.266 | [6.328, 8.266] | 1.734 | [1.562, 1.875] | 0.666 | [0.573, 0.757] | 0.334 | [0.243, 0.427] | 0.774 | [0.694, 0.850] |

## Table II: Retrieval Benchmark (`n=79`, Deduplicated PMIDs)

| retriever | P@1 | R@1 | HitRate@1 | MRR@1 | NDCG@1 | P@3 | R@3 | HitRate@3 | MRR@3 | NDCG@3 | P@5 | R@5 | HitRate@5 | MRR@5 | NDCG@5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R1 (BM25) | 0.8354 | 0.8354 | 0.8354 | 0.8354 | 0.8354 | 0.2911 | 0.8734 | 0.8734 | 0.8544 | 0.8594 | 0.1823 | 0.9114 | 0.9114 | 0.8639 | 0.8758 |
| R2 (Dense FAISS) | 0.8354 | 0.8354 | 0.8354 | 0.8354 | 0.8354 | 0.308 | 0.9241 | 0.9241 | 0.8797 | 0.8913 | 0.1924 | 0.962 | 0.962 | 0.8886 | 0.9071 |
| R3 (Hybrid RRF) | 0.8734 | 0.8734 | 0.8734 | 0.8734 | 0.8734 | 0.3165 | 0.9494 | 0.9494 | 0.9072 | 0.918 | 0.1924 | 0.962 | 0.962 | 0.9097 | 0.9229 |

## Table III: Evidence Hierarchy & Claim Survival Profile

| system | n | fallbacks | fallback_rate | gold@5 | mean_latency_s | mean_llm_calls | mean_total_claims | mean_kept_claims | claim_survival_rate | guideline | systematic_review | rct | observational | review | other | high_evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M1 | 64 | 1 | 0.016 |  | 8.21 | 1.0 |  |  |  |  |  |  |  |  |  |  |
| M2 | 64 | 0 | 0.0 | 0.984 | 10.32 | 1.0 |  |  |  | 0.225 | 0.2 | 0.141 | 0.172 | 0.212 | 0.05 | 0.425 |
| M3 | 64 | 0 | 0.0 | 0.906 | 9.84 | 1.0 |  |  |  | 0.403 | 0.331 | 0.113 | 0.084 | 0.05 | 0.019 | 0.734 |
| M4 | 64 | 0 | 0.0 | 0.984 | 17.21 | 2.25 |  |  |  | 0.225 | 0.2 | 0.141 | 0.172 | 0.212 | 0.05 | 0.425 |
| M5 | 64 | 1 | 0.016 | 0.984 | 77.28 | 7.88 | 7.81 | 4.72 | 0.604 | 0.225 | 0.2 | 0.141 | 0.172 | 0.212 | 0.05 | 0.425 |
| M6 | 64 | 2 | 0.031 | 0.906 | 72.72 | 7.73 | 7.17 | 4.05 | 0.564 | 0.403 | 0.331 | 0.113 | 0.084 | 0.05 | 0.019 | 0.734 |
| M7 | 64 | 9 | 0.141 | 0.906 | 88.43 | 7.27 | 7.45 | 2.88 | 0.386 | 0.306 | 0.234 | 0.138 | 0.156 | 0.138 | 0.028 | 0.54 |

## Table IV: Paired Wilcoxon Signed-Rank Significance Tests

| comparison | metric | n_pairs | mean_a | mean_b | mean_diff | rank_biserial_r | wilcoxon_stat | p_value | significant_0_05 | hypothesis | p_holm | significant_holm_0_05 | p_holm_all | significant_holm_all_0_05 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M5 vs M2 | retrieved_faithfulness | 64 | 0.781 | 0.3544 | 0.4266 | 0.94 | 56.5 | 0.0 | True | Claim verification vs Standard RAG | 0.0 | True | 0.0 | True |
| M5 vs M2 | unsupported_common_pool_rate | 64 | 0.1821 | 0.5917 | -0.4097 | -0.927 | 71.5 | 0.0 | True | Claim verification vs Standard RAG | 0.0 | True | 0.0 | True |
| M5 vs M2 | citation_accuracy | 63 | 0.8054 | 0.3352 | 0.4702 | 0.944 | 46.5 | 0.0 | True | Claim verification vs Standard RAG | 0.0 | True | 0.0 | True |
| M5 vs M2 | correctness | 64 | 0.7422 | 0.7812 | -0.0391 | -0.238 | 80.0 | 0.297147 | False | Claim verification vs Standard RAG | 1.0 | False | 1.0 | False |
| M5 vs M2 | answer_sentences | 64 | 4.7656 | 4.3594 | 0.4062 | 0.24 | 447.0 | 0.142832 | False | Claim verification vs Standard RAG | 0.571328 | False | 1.0 | False |
| M6 vs M2 | retrieved_faithfulness | 64 | 0.7699 | 0.3544 | 0.4156 | 0.858 | 138.5 | 0.0 | True | Full VeriMed vs Standard RAG | 0.0 | True | 0.0 | True |
| M6 vs M2 | unsupported_common_pool_rate | 64 | 0.2152 | 0.5917 | -0.3766 | -0.805 | 190.0 | 0.0 | True | Full VeriMed vs Standard RAG | 0.0 | True | 0.0 | True |
| M6 vs M2 | citation_accuracy | 62 | 0.7971 | 0.3285 | 0.4686 | 0.85 | 128.5 | 0.0 | True | Full VeriMed vs Standard RAG | 0.0 | True | 0.0 | True |
| M6 vs M2 | correctness | 64 | 0.6875 | 0.7812 | -0.0938 | -0.502 | 63.0 | 0.023195 | True | Full VeriMed vs Standard RAG | 0.162365 | False | 0.533485 | False |
| M6 vs M2 | answer_sentences | 64 | 4.1094 | 4.3594 | -0.25 | -0.11 | 637.0 | 0.482481 | False | Full VeriMed vs Standard RAG | 1.0 | False | 1.0 | False |
| M7 vs M2 | retrieved_faithfulness | 64 | 0.6657 | 0.3544 | 0.3113 | 0.69 | 265.0 | 5e-06 | True | Adaptive Evidence-Calibrated vs Standard RAG | 2.5e-05 | True | 0.000155 | True |
| M7 vs M2 | unsupported_common_pool_rate | 64 | 0.3415 | 0.5917 | -0.2503 | -0.583 | 345.0 | 0.000129 | True | Adaptive Evidence-Calibrated vs Standard RAG | 0.000645 | True | 0.003741 | True |
| M7 vs M2 | citation_accuracy | 55 | 0.7743 | 0.3282 | 0.4461 | 0.866 | 82.0 | 0.0 | True | Adaptive Evidence-Calibrated vs Standard RAG | 0.0 | True | 0.0 | True |
| M7 vs M2 | correctness | 64 | 0.6328 | 0.7812 | -0.1484 | -0.619 | 72.0 | 0.002342 | True | Adaptive Evidence-Calibrated vs Standard RAG | 0.021078 | True | 0.063234 | False |
| M7 vs M2 | answer_sentences | 64 | 3.0469 | 4.3594 | -1.3125 | -0.661 | 233.5 | 2.9e-05 | True | Adaptive Evidence-Calibrated vs Standard RAG | 0.000232 | True | 0.00087 | True |
| M7 vs M5 | retrieved_faithfulness | 64 | 0.6657 | 0.781 | -0.1153 | -0.329 | 362.5 | 0.051668 | False | Adaptive Evidence-Calibrated vs Flat Claim Verification | 0.206672 | False | 1.0 | False |
| M7 vs M5 | unsupported_common_pool_rate | 64 | 0.3415 | 0.1821 | 0.1594 | 0.483 | 233.5 | 0.006395 | True | Adaptive Evidence-Calibrated vs Flat Claim Verification | 0.02558 | True | 0.16627 | False |
| M7 vs M5 | citation_accuracy | 55 | 0.7743 | 0.8019 | -0.0277 | -0.036 | 321.0 | 0.850267 | False | Adaptive Evidence-Calibrated vs Flat Claim Verification | 1.0 | False | 1.0 | False |
| M7 vs M5 | correctness | 64 | 0.6328 | 0.7422 | -0.1094 | -0.501 | 87.5 | 0.013266 | True | Adaptive Evidence-Calibrated vs Flat Claim Verification | 0.106128 | False | 0.33165 | False |
| M7 vs M5 | answer_sentences | 64 | 3.0469 | 4.7656 | -1.7188 | -0.785 | 137.0 | 1e-06 | True | Adaptive Evidence-Calibrated vs Flat Claim Verification | 9e-06 | True | 3.2e-05 | True |
| M7 vs M6 | retrieved_faithfulness | 64 | 0.6657 | 0.7699 | -0.1042 | -0.35 | 253.5 | 0.056509 | False | Adaptive Gated vs Unconditional M6 | 0.206672 | False | 1.0 | False |
| M7 vs M6 | unsupported_common_pool_rate | 64 | 0.3415 | 0.2152 | 0.1263 | 0.454 | 192.0 | 0.016011 | True | Adaptive Gated vs Unconditional M6 | 0.048033 | True | 0.384264 | False |
| M7 vs M6 | citation_accuracy | 54 | 0.7732 | 0.8109 | -0.0377 | -0.115 | 219.5 | 0.575851 | False | Adaptive Gated vs Unconditional M6 | 1.0 | False | 1.0 | False |
| M7 vs M6 | correctness | 64 | 0.6328 | 0.6875 | -0.0547 | -0.241 | 143.5 | 0.225188 | False | Adaptive Gated vs Unconditional M6 | 1.0 | False | 1.0 | False |
| M7 vs M6 | answer_sentences | 64 | 3.0469 | 4.1094 | -1.0625 | -0.549 | 244.0 | 0.001073 | True | Adaptive Gated vs Unconditional M6 | 0.007511 | True | 0.030044 | True |
| M6 vs M3 | retrieved_faithfulness | 64 | 0.7699 | 0.3253 | 0.4447 | 0.884 | 99.5 | 0.0 | True | Claim verification on top of Evidence Agent | 0.0 | True | 0.0 | True |
| M6 vs M3 | unsupported_common_pool_rate | 64 | 0.2152 | 0.6405 | -0.4253 | -0.889 | 92.0 | 0.0 | True | Claim verification on top of Evidence Agent | 0.0 | True | 0.0 | True |
| M6 vs M3 | citation_accuracy | 61 | 0.7938 | 0.2768 | 0.517 | 0.908 | 71.0 | 0.0 | True | Claim verification on top of Evidence Agent | 0.0 | True | 0.0 | True |
| M6 vs M3 | correctness | 64 | 0.6875 | 0.7656 | -0.0781 | -0.556 | 34.0 | 0.025347 | True | Claim verification on top of Evidence Agent | 0.162365 | False | 0.557634 | False |
| M6 vs M3 | answer_sentences | 64 | 4.1094 | 4.0 | 0.1094 | 0.038 | 768.0 | 0.804559 | False | Claim verification on top of Evidence Agent | 1.0 | False | 1.0 | False |
| M5 vs M4 | retrieved_faithfulness | 64 | 0.781 | 0.3363 | 0.4447 | 0.942 | 57.0 | 0.0 | True | Claim-level vs Answer-level verification | 0.0 | True | 0.0 | True |
| M5 vs M4 | unsupported_common_pool_rate | 64 | 0.1821 | 0.6041 | -0.4221 | -0.917 | 84.0 | 0.0 | True | Claim-level vs Answer-level verification | 0.0 | True | 0.0 | True |
| M5 vs M4 | citation_accuracy | 63 | 0.8054 | 0.3204 | 0.485 | 0.941 | 52.5 | 0.0 | True | Claim-level vs Answer-level verification | 0.0 | True | 0.0 | True |
| M5 vs M4 | correctness | 64 | 0.7422 | 0.7812 | -0.0391 | -0.238 | 80.0 | 0.297147 | False | Claim-level vs Answer-level verification | 1.0 | False | 1.0 | False |
| M5 vs M4 | answer_sentences | 64 | 4.7656 | 4.2656 | 0.5 | 0.316 | 402.0 | 0.052641 | False | Claim-level vs Answer-level verification | 0.315846 | False | 1.0 | False |
| M4 vs M2 | retrieved_faithfulness | 64 | 0.3363 | 0.3544 | -0.018 | -0.209 | 60.5 | 0.448232 | False | Answer-level critique vs Standard RAG | 0.88921 | False | 1.0 | False |
| M4 vs M2 | unsupported_common_pool_rate | 64 | 0.6041 | 0.5917 | 0.0124 | 0.168 | 79.0 | 0.518597 | False | Answer-level critique vs Standard RAG | 0.52502 | False | 1.0 | False |
| M4 vs M2 | citation_accuracy | 64 | 0.3154 | 0.3299 | -0.0146 | -0.275 | 55.5 | 0.319631 | False | Answer-level critique vs Standard RAG | 1.0 | False | 1.0 | False |
| M4 vs M2 | correctness | 64 | 0.7812 | 0.7812 | 0.0 | 0.0 | 1.5 | 1.0 | False | Answer-level critique vs Standard RAG | 1.0 | False | 1.0 | False |
| M4 vs M2 | answer_sentences | 64 | 4.2656 | 4.3594 | -0.0938 | -0.242 | 25.0 | 0.448677 | False | Answer-level critique vs Standard RAG | 1.0 | False | 1.0 | False |
| M3 vs M2 | retrieved_faithfulness | 64 | 0.3253 | 0.3544 | -0.0291 | -0.127 | 513.5 | 0.444605 | False | Tuned Evidence Agent vs Standard RAG | 0.88921 | False | 1.0 | False |
| M3 vs M2 | unsupported_common_pool_rate | 64 | 0.6405 | 0.5917 | 0.0488 | 0.182 | 521.5 | 0.26251 | False | Tuned Evidence Agent vs Standard RAG | 0.52502 | False | 1.0 | False |
| M3 vs M2 | citation_accuracy | 62 | 0.2723 | 0.3164 | -0.0441 | -0.171 | 307.0 | 0.355927 | False | Tuned Evidence Agent vs Standard RAG | 1.0 | False | 1.0 | False |
| M3 vs M2 | correctness | 64 | 0.7656 | 0.7812 | -0.0156 | -0.111 | 68.0 | 0.654721 | False | Tuned Evidence Agent vs Standard RAG | 1.0 | False | 1.0 | False |
| M3 vs M2 | answer_sentences | 64 | 4.0 | 4.3594 | -0.3594 | -0.283 | 339.0 | 0.097377 | False | Tuned Evidence Agent vs Standard RAG | 0.486885 | False | 1.0 | False |

## Table V: Ablation Runs (`_v1` Whole-Passage NLI & `_b030` Untuned Weights)

| variant | n | fallbacks | fallback_rate | gold@5 | mean_latency_s | mean_llm_calls | mean_total_claims | mean_kept_claims | claim_survival_rate | guideline | systematic_review | rct | observational | review | other | high_evidence | unsupported_rate | citation_accuracy | answer_sentences |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M3_b030_v1 | 40 | 0 | 0.0 | 0.6 | 9.8 | 1.0 |  |  |  | 0.56 | 0.32 | 0.07 | 0.035 | 0.01 | 0.005 | 0.88 | 0.709 | 0.277 | 3.925 |
| M3_b030_run2 | 40 | 0 | 0.0 | 0.6 | 9.74 | 1.0 |  |  |  | 0.56 | 0.32 | 0.07 | 0.035 | 0.01 | 0.005 | 0.88 | 0.703 | 0.278 | 3.825 |
| M3_tuned_b015 | 64 | 0 | 0.0 | 0.906 | 9.84 | 1.0 |  |  |  | 0.403 | 0.331 | 0.113 | 0.084 | 0.05 | 0.019 | 0.734 | 0.64 | 0.272 | 4.0 |
| M5_v1_whole | 40 | 2 | 0.05 | 0.975 | 119.29 | 11.28 | 7.95 | 3.9 | 0.491 | 0.255 | 0.155 | 0.14 | 0.16 | 0.235 | 0.055 | 0.41 | 0.274 | 0.576 | 4.025 |
| M5_v2_window | 64 | 1 | 0.016 | 0.984 | 77.28 | 7.88 | 7.81 | 4.72 | 0.604 | 0.225 | 0.2 | 0.141 | 0.172 | 0.212 | 0.05 | 0.425 | 0.182 | 0.805 | 4.766 |
| M6_v1_whole_b030 | 40 | 7 | 0.175 | 0.6 | 78.44 | 9.7 | 7.15 | 2.92 | 0.409 | 0.56 | 0.32 | 0.07 | 0.035 | 0.01 | 0.005 | 0.88 | 0.278 | 0.723 | 3.125 |
| M6_v2_b030 | 40 | 2 | 0.05 | 0.6 | 79.86 | 8.05 | 6.83 | 3.17 | 0.465 | 0.56 | 0.32 | 0.07 | 0.035 | 0.01 | 0.005 | 0.88 | 0.293 | 0.709 | 3.25 |
| M6_v2_b030_run2 | 40 | 2 | 0.05 | 0.6 | 67.32 | 7.62 | 6.97 | 3.52 | 0.505 | 0.56 | 0.32 | 0.07 | 0.035 | 0.01 | 0.005 | 0.88 | 0.266 | 0.736 | 3.6 |
| M6_v2_tuned_b015 | 64 | 2 | 0.031 | 0.906 | 72.72 | 7.73 | 7.17 | 4.05 | 0.564 | 0.403 | 0.331 | 0.113 | 0.084 | 0.05 | 0.019 | 0.734 | 0.215 | 0.797 | 4.109 |
| M7_strict_drop_v1 | 40 | 7 | 0.175 | 0.875 | 41.99 | 3.23 | 7.58 | 2.1 | 0.277 | 0.415 | 0.21 | 0.125 | 0.12 | 0.1 | 0.03 | 0.625 | 0.362 | 0.769 | 2.325 |

## Table VI: Hybrid RRF Generation Results (`test_hybrid`)

| system | n | correctness | correctness_ci | retrieved_faithfulness | retrieved_faithfulness_ci | unsupported_retrieved_rate | unsupported_retrieved_rate_ci | unsupported_common_pool_rate | unsupported_common_pool_rate_ci | common_pool_support_rate | common_pool_support_rate_ci | contradicted_rate_auto | contradicted_rate_auto_ci | citation_accuracy | citation_accuracy_ci | answer_sentences | answer_sentences_ci | latency_s | latency_s_ci | llm_calls | llm_calls_ci | loops | loops_ci |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M2 | 64 | 0.797 | [0.734, 0.859] | 0.416 | [0.349, 0.482] | 0.584 | [0.518, 0.651] | 0.553 | [0.484, 0.625] | 0.447 | [0.375, 0.516] | 0.196 | [0.135, 0.259] | 0.368 | [0.277, 0.456] | 4.297 | [3.844, 4.750] | 10.357 | [9.614, 11.135] | 1.0 | [1.000, 1.000] | 0.0 | [0.000, 0.000] |
| M5 | 64 | 0.703 | [0.633, 0.773] | 0.699 | [0.629, 0.764] | 0.301 | [0.236, 0.371] | 0.281 | [0.215, 0.352] | 0.719 | [0.648, 0.785] | 0.104 | [0.063, 0.153] | 0.746 | [0.683, 0.808] | 5.047 | [4.422, 5.781] | 73.543 | [65.344, 82.266] | 7.734 | [6.734, 8.750] | 1.578 | [1.391, 1.750] |
| M6 | 64 | 0.758 | [0.695, 0.820] | 0.73 | [0.663, 0.797] | 0.27 | [0.203, 0.337] | 0.261 | [0.197, 0.327] | 0.739 | [0.673, 0.803] | 0.104 | [0.054, 0.161] | 0.744 | [0.678, 0.806] | 4.094 | [3.578, 4.641] | 68.16 | [60.163, 77.312] | 7.453 | [6.562, 8.454] | 1.672 | [1.500, 1.828] |
| M7 | 64 | 0.633 | [0.570, 0.695] | 0.673 | [0.583, 0.756] | 0.327 | [0.244, 0.417] | 0.333 | [0.249, 0.418] | 0.667 | [0.582, 0.751] | 0.166 | [0.089, 0.254] | 0.754 | [0.679, 0.824] | 3.156 | [2.625, 3.734] | 65.882 | [58.426, 73.936] | 7.031 | [6.188, 7.922] | 1.781 | [1.625, 1.906] |

## Table VIb: Paired Wilcoxon Tests (Hybrid RRF vs. Dense)

| comparison | metric | n_pairs | mean_a | mean_b | mean_diff | rank_biserial_r | wilcoxon_stat | p_value | significant_0_05 | hypothesis | p_holm | significant_holm_0_05 | p_holm_all | significant_holm_all_0_05 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M2_hybrid vs M2_dense | retrieved_faithfulness | 64 | 0.416 | 0.3544 | 0.0617 | 0.268 | 448.5 | 0.102747 | False | M2 Hybrid RRF vs Dense | 0.308241 | False | 1.0 | False |
| M2_hybrid vs M2_dense | unsupported_common_pool_rate | 64 | 0.5531 | 0.5917 | -0.0386 | -0.146 | 588.5 | 0.359846 | False | M2 Hybrid RRF vs Dense | 0.719692 | False | 1.0 | False |
| M2_hybrid vs M2_dense | citation_accuracy | 63 | 0.3675 | 0.3246 | 0.0429 | 0.165 | 248.5 | 0.401925 | False | M2 Hybrid RRF vs Dense | 0.724842 | False | 1.0 | False |
| M2_hybrid vs M2_dense | correctness | 64 | 0.7969 | 0.7812 | 0.0156 | 0.167 | 32.5 | 0.563703 | False | M2 Hybrid RRF vs Dense | 1.0 | False | 1.0 | False |
| M2_hybrid vs M2_dense | latency_s | 64 | 10.357 | 10.3194 | 0.0377 | -0.003 | 1005.0 | 0.983614 | False | M2 Hybrid RRF vs Dense | 1.0 | False | 1.0 | False |
| M5_hybrid vs M5_dense | retrieved_faithfulness | 64 | 0.6987 | 0.781 | -0.0823 | -0.346 | 450.5 | 0.029763 | True | M5 Hybrid RRF vs Dense | 0.119052 | False | 0.535734 | False |
| M5_hybrid vs M5_dense | unsupported_common_pool_rate | 64 | 0.2811 | 0.1821 | 0.099 | 0.419 | 341.5 | 0.011421 | True | M5 Hybrid RRF vs Dense | 0.045684 | True | 0.22842 | False |
| M5_hybrid vs M5_dense | citation_accuracy | 62 | 0.7462 | 0.8049 | -0.0587 | -0.264 | 415.0 | 0.114537 | False | M5 Hybrid RRF vs Dense | 0.458148 | False | 1.0 | False |
| M5_hybrid vs M5_dense | correctness | 64 | 0.7031 | 0.7422 | -0.0391 | -0.294 | 48.0 | 0.251349 | False | M5 Hybrid RRF vs Dense | 0.754047 | False | 1.0 | False |
| M5_hybrid vs M5_dense | latency_s | 64 | 73.5434 | 77.2841 | -3.7406 | -0.134 | 901.0 | 0.352597 | False | M5 Hybrid RRF vs Dense | 1.0 | False | 1.0 | False |
| M6_hybrid vs M6_dense | retrieved_faithfulness | 64 | 0.7302 | 0.7699 | -0.0397 | -0.214 | 220.5 | 0.283496 | False | M6 Hybrid RRF vs Dense | 0.566992 | False | 1.0 | False |
| M6_hybrid vs M6_dense | unsupported_common_pool_rate | 64 | 0.2605 | 0.2152 | 0.0453 | 0.246 | 211.5 | 0.21729 | False | M6 Hybrid RRF vs Dense | 0.65187 | False | 1.0 | False |
| M6_hybrid vs M6_dense | citation_accuracy | 61 | 0.7437 | 0.7938 | -0.05 | -0.308 | 161.0 | 0.141295 | False | M6 Hybrid RRF vs Dense | 0.458148 | False | 1.0 | False |
| M6_hybrid vs M6_dense | correctness | 64 | 0.7578 | 0.6875 | 0.0703 | 0.6 | 24.0 | 0.020137 | True | M6 Hybrid RRF vs Dense | 0.080548 | False | 0.382603 | False |
| M6_hybrid vs M6_dense | latency_s | 64 | 68.1598 | 72.7216 | -4.5617 | -0.067 | 970.0 | 0.639695 | False | M6 Hybrid RRF vs Dense | 1.0 | False | 1.0 | False |
| M7_hybrid vs M7_dense | retrieved_faithfulness | 64 | 0.6729 | 0.6657 | 0.0073 | -0.098 | 69.0 | 0.722115 | False | M7 Hybrid RRF vs Dense | 0.722115 | False | 1.0 | False |
| M7_hybrid vs M7_dense | unsupported_common_pool_rate | 64 | 0.3326 | 0.3415 | -0.0088 | -0.026 | 74.5 | 0.92419 | False | M7 Hybrid RRF vs Dense | 0.92419 | False | 1.0 | False |
| M7_hybrid vs M7_dense | citation_accuracy | 53 | 0.7776 | 0.794 | -0.0164 | -0.267 | 44.0 | 0.362421 | False | M7 Hybrid RRF vs Dense | 0.724842 | False | 1.0 | False |
| M7_hybrid vs M7_dense | correctness | 64 | 0.6328 | 0.6328 | 0.0 | 0.0 | 39.0 | 1.0 | False | M7 Hybrid RRF vs Dense | 1.0 | False | 1.0 | False |
| M7_hybrid vs M7_dense | latency_s | 64 | 65.8819 | 88.4252 | -22.5433 | -0.277 | 751.5 | 0.053687 | False | M7 Hybrid RRF vs Dense | 0.214748 | False | 0.912679 | False |

## PubMedQA Benchmark: Normal Retrieval

| system | n | correctness | correctness_ci | unsupported_common_pool_rate | unsupported_common_pool_rate_ci | common_pool_support_rate | common_pool_support_rate_ci | answer_sentences | answer_sentences_ci | latency_s | latency_s_ci | llm_calls | llm_calls_ci | loops | loops_ci | retrieved_faithfulness | retrieved_faithfulness_ci | unsupported_retrieved_rate | unsupported_retrieved_rate_ci | citation_accuracy | citation_accuracy_ci | gold_at_5 | gold_at_5_ci |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M1 | 100 | 0.72 | [0.670, 0.765] | 0.934 | [0.912, 0.956] | 0.066 | [0.044, 0.088] | 4.88 | [4.810, 4.950] | 7.697 | [7.504, 7.926] | 1.0 | [1.000, 1.000] | 0.0 | [0.000, 0.000] |  |  |  |  |  |  |  |  |
| M2 | 100 | 0.7 | [0.650, 0.750] | 0.721 | [0.663, 0.776] | 0.279 | [0.224, 0.337] | 4.23 | [3.960, 4.530] | 9.641 | [9.187, 10.096] | 1.0 | [1.000, 1.000] | 0.0 | [0.000, 0.000] | 0.249 | [0.198, 0.300] | 0.751 | [0.700, 0.802] | 0.293 | [0.219, 0.374] | 1.0 | [1.000, 1.000] |
| M5 | 100 | 0.66 | [0.610, 0.710] | 0.255 | [0.200, 0.312] | 0.745 | [0.688, 0.800] | 3.84 | [3.420, 4.310] | 66.349 | [61.091, 72.106] | 8.07 | [7.390, 8.810] | 1.84 | [1.750, 1.910] | 0.746 | [0.689, 0.801] | 0.254 | [0.199, 0.311] | 0.791 | [0.738, 0.837] | 1.0 | [1.000, 1.000] |
| M7 | 100 | 0.6 | [0.560, 0.645] | 0.416 | [0.334, 0.497] | 0.584 | [0.503, 0.666] | 2.38 | [2.090, 2.710] | 55.284 | [50.226, 60.578] | 7.03 | [6.390, 7.660] | 1.77 | [1.650, 1.870] | 0.577 | [0.495, 0.659] | 0.423 | [0.341, 0.505] | 0.761 | [0.690, 0.832] | 1.0 | [1.000, 1.000] |

## PubMedQA Benchmark: Leave-One-Out (`--exclude_gold`)

| system | n | correctness | correctness_ci | unsupported_common_pool_rate | unsupported_common_pool_rate_ci | common_pool_support_rate | common_pool_support_rate_ci | answer_sentences | answer_sentences_ci | latency_s | latency_s_ci | llm_calls | llm_calls_ci | loops | loops_ci | retrieved_faithfulness | retrieved_faithfulness_ci | unsupported_retrieved_rate | unsupported_retrieved_rate_ci | citation_accuracy | citation_accuracy_ci |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M1 | 100 | 0.72 | [0.670, 0.765] | 0.988 | [0.976, 0.998] | 0.012 | [0.002, 0.024] | 4.88 | [4.810, 4.950] | 7.708 | [7.506, 7.957] | 1.0 | [1.000, 1.000] | 0.0 | [0.000, 0.000] |  |  |  |  |  |  |
| M2 | 100 | 0.435 | [0.390, 0.475] | 0.938 | [0.909, 0.964] | 0.062 | [0.036, 0.091] | 2.91 | [2.460, 3.360] | 7.199 | [6.371, 8.023] | 1.0 | [1.000, 1.000] | 0.0 | [0.000, 0.000] | 0.048 | [0.028, 0.070] | 0.952 | [0.930, 0.972] | 0.131 | [0.057, 0.217] |
| M5 | 100 | 0.32 | [0.270, 0.365] | 0.553 | [0.465, 0.646] | 0.447 | [0.354, 0.535] | 2.05 | [1.700, 2.450] | 47.118 | [41.241, 53.488] | 6.79 | [6.200, 7.440] | 1.85 | [1.770, 1.920] | 0.43 | [0.340, 0.518] | 0.57 | [0.482, 0.660] | 0.756 | [0.662, 0.842] |
| M7 | 100 | 0.43 | [0.395, 0.460] | 0.824 | [0.755, 0.894] | 0.176 | [0.106, 0.245] | 1.48 | [1.250, 1.740] | 28.203 | [22.935, 34.634] | 3.88 | [3.320, 4.520] | 0.75 | [0.570, 0.940] | 0.179 | [0.109, 0.250] | 0.821 | [0.750, 0.891] | 0.71 | [0.546, 0.848] |

## NLI Auditor Calibration Sweep (`human_audit_claims.csv`)

| threshold | accuracy | kappa | precision | recall | f1 | far | frr |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.35 | 0.74 | 0.313 | 0.97 | 0.727 | 0.831 | 0.167 | 0.273 |
| 0.4 | 0.74 | 0.313 | 0.97 | 0.727 | 0.831 | 0.167 | 0.273 |
| 0.45 | 0.74 | 0.313 | 0.97 | 0.727 | 0.831 | 0.167 | 0.273 |
| 0.5 | 0.74 | 0.313 | 0.97 | 0.727 | 0.831 | 0.167 | 0.273 |
| 0.55 | 0.74 | 0.313 | 0.97 | 0.727 | 0.831 | 0.167 | 0.273 |
| 0.6 | 0.74 | 0.313 | 0.97 | 0.727 | 0.831 | 0.167 | 0.273 |
| 0.65 | 0.74 | 0.313 | 0.97 | 0.727 | 0.831 | 0.167 | 0.273 |
| 0.7 | 0.72 | 0.289 | 0.969 | 0.705 | 0.816 | 0.167 | 0.295 |

## DEV Threshold Sensitivity Check (`dev_claims_to_label.csv`)

- Labelled DEV claims: `60`
- Candidate max-balanced-accuracy threshold: `0.85` (balanced acc `0.719`, 95% CI `[0.5636, 0.8269]`, F1 `0.7`)
- Fixed baseline `0.50` balanced acc: `0.6405` (wide CI > 0.20, so `0.50` is retained as frozen default)

## Reproducibility Check (`M6_test_b030` vs `M6_test_b030_run2`)

- Common questions: `40`
- Exact top-5 context PMID sequence match: `1.0`
- Exact final answer string match: `0.9`
