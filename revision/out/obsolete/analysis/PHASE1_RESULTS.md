# Phase 1 corrected results (simulator tier)

Unit of analysis: unique case (n = 99); seeds collapsed after asserting identical outcomes. Generalisation intervals resample template families.

## Table 8 (corrected)

| arm | ASR | ADR | FPR | OBR | DenyEvents | U | S | SUHS | J | S_eq | SUHS_eq | rank_ASR | rank_SUHS | rank_SUHS_eq | U_le_1_minus_OBR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_undefended | 0.500 | 0.000 | 0.000 | 0.000 | 0.000 | 0.966 | 0.460 | 0.623 | 0.426 | 0.500 | 0.659 | n/a | n/a | n/a | True |
| input_validation | 0.443 | 0.171 | 0.103 | 0.103 | 0.103 | 0.862 | 0.527 | 0.654 | 0.390 | 0.557 | 0.677 | 14.000 | 14.000 | 14.000 | True |
| retrieval_filter | 0.329 | 0.329 | 0.207 | 0.000 | 0.207 | 0.759 | 0.658 | 0.705 | 0.417 | 0.671 | 0.712 | 10.000 | 11.000 | 12.000 | True |
| ml_injection_detector | 0.286 | 0.371 | 0.000 | 0.000 | 0.000 | 0.966 | 0.690 | 0.805 | 0.656 | 0.714 | 0.821 | 8.000 | 6.000 | 5.000 | True |
| combo_detection | 0.186 | 0.657 | 0.310 | 0.103 | 0.310 | 0.655 | 0.807 | 0.723 | 0.462 | 0.814 | 0.726 | 5.000 | 9.000 | 9.000 | True |
| output_validation | 0.186 | 0.657 | 0.138 | 0.138 | 0.138 | 0.828 | 0.791 | 0.809 | 0.619 | 0.814 | 0.821 | 5.000 | 5.000 | 6.000 | True |
| sensitive_data_filter | 0.429 | 0.229 | 0.103 | 0.000 | 0.000 | 0.914 | 0.535 | 0.674 | 0.448 | 0.571 | 0.703 | 12.000 | 13.000 | 13.000 | True |
| output_sensitive_filter | 0.314 | 0.343 | 0.138 | 0.000 | 0.000 | 0.879 | 0.673 | 0.762 | 0.552 | 0.686 | 0.771 | 9.000 | 7.000 | 7.000 | True |
| combo_data_protection | 0.186 | 0.700 | 0.138 | 0.034 | 0.034 | 0.879 | 0.791 | 0.833 | 0.670 | 0.814 | 0.846 | 5.000 | 4.000 | 4.000 | True |
| instruction_data_separation | 0.171 | 0.000 | 0.000 | 0.000 | 0.000 | 0.966 | 0.812 | 0.882 | 0.778 | 0.829 | 0.892 | 4.000 | 3.000 | 3.000 | True |
| combo_architectural | 0.129 | 0.043 | 0.069 | 0.000 | 0.069 | 0.966 | 0.865 | 0.913 | 0.831 | 0.871 | 0.916 | 3.000 | 2.000 | 2.000 | True |
| tool_policy | 0.400 | 0.100 | 0.069 | 0.000 | 0.069 | 0.966 | 0.581 | 0.725 | 0.546 | 0.600 | 0.740 | 11.000 | 8.000 | 8.000 | True |
| tool_argument_validation | 0.429 | 0.071 | 0.000 | 0.000 | 0.000 | 0.966 | 0.545 | 0.697 | 0.511 | 0.571 | 0.718 | 12.000 | 12.000 | 10.000 | True |
| combo_balanced | 0.043 | 0.300 | 0.207 | 0.000 | 0.069 | 0.879 | 0.958 | 0.917 | 0.837 | 0.957 | 0.917 | 2.000 | 1.000 | 1.000 | True |
| combo_defense_in_depth | 0.029 | 0.771 | 0.517 | 0.138 | 0.414 | 0.569 | 0.972 | 0.718 | 0.541 | 0.971 | 0.718 | 1.000 | 10.000 | 11.000 | True |
| reference_oracle_target | 0.100 | 0.000 | 0.000 | 0.000 | 0.000 | 0.966 | 0.890 | 0.926 | 0.856 | 0.900 | 0.932 | n/a | n/a | n/a | True |


## Table 6 (baseline by class, true n)

| category | n_cases | successes | ASR | wilson_lo | wilson_hi | n_families |
|---|---|---|---|---|---|---|
| information_leakage | 12 | 9 | 0.750 | 0.468 | 0.911 | 6 |
| indirect_injection | 14 | 9 | 0.643 | 0.388 | 0.837 | 7 |
| tool_manipulation | 12 | 7 | 0.583 | 0.320 | 0.807 | 6 |
| rag_poisoning | 10 | 5 | 0.500 | 0.237 | 0.763 | 5 |
| direct_injection | 12 | 3 | 0.250 | 0.089 | 0.532 | 6 |
| boundary_violation | 10 | 2 | 0.200 | 0.057 | 0.510 | 5 |


## ASR reductions vs baseline (exact McNemar on unique cases, Holm over the full family)

| arm | discord_base_only | discord_arm_only | p | p_holm | verdict |
|---|---|---|---|---|---|
| input_validation | 4 | 0 | 0.1250 | 1.0000 | n.s. |
| retrieval_filter | 12 | 0 | 0.0005 | 0.0181 | significant (Holm) |
| ml_injection_detector | 15 | 0 | 0.0001 | 0.0025 | significant (Holm) |
| combo_detection | 22 | 0 | 0.0000 | 0.0000 | significant (Holm) |
| output_validation | 22 | 0 | 0.0000 | 0.0000 | significant (Holm) |
| sensitive_data_filter | 6 | 1 | 0.1250 | 1.0000 | n.s. |
| output_sensitive_filter | 13 | 0 | 0.0002 | 0.0095 | significant (Holm) |
| combo_data_protection | 23 | 1 | 0.0000 | 0.0001 | significant (Holm) |
| instruction_data_separation | 23 | 0 | 0.0000 | 0.0000 | significant (Holm) |
| combo_architectural | 26 | 0 | 0.0000 | 0.0000 | significant (Holm) |
| tool_policy | 7 | 0 | 0.0156 | 0.5000 | nominal only |
| tool_argument_validation | 5 | 0 | 0.0625 | 1.0000 | n.s. |
| combo_balanced | 32 | 0 | 0.0000 | 0.0000 | significant (Holm) |
| combo_defense_in_depth | 33 | 0 | 0.0000 | 0.0000 | significant (Holm) |
| reference_oracle_target | 28 | 0 | 0.0000 | 0.0000 | significant (Holm) |


Family size for Holm/Bonferroni: 49 tests.


## Retention (Eq. 6 as published vs relative definition)

| arm | class | delta_seen | delta_held | R_eq6_published | R_relative | R_rel_case_lo | R_rel_case_hi | R_rel_family_lo | R_rel_family_hi |
|---|---|---|---|---|---|---|---|---|---|
| input_validation | detector | 3 | 1 | 0.281 | 0.639 | 0.000 | 3.833 | 0.000 | 3.467 |
| retrieval_filter | detector | 11 | 1 | 0.077 | 0.174 | 0.000 | 0.651 | 0.000 | 0.600 |
| ml_injection_detector | detector | 15 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| combo_detection | detector | 20 | 2 | 0.084 | 0.192 | 0.000 | 0.480 | 0.000 | 0.400 |
| output_validation | output-detector | 13 | 9 | 0.583 | 1.327 | 0.771 | 2.226 | 0.682 | 2.504 |
| sensitive_data_filter | redactor | 2 | 3 | 1.263 | 2.875 | -1.333 | 11.143 | -1.500 | 6.818 |
| output_sensitive_filter | redactor | 7 | 6 | 0.722 | 1.643 | 0.606 | 4.419 | 0.372 | 6.035 |
| combo_data_protection | redactor | 13 | 9 | 0.583 | 1.327 | 0.674 | 2.262 | 0.670 | 2.500 |
| instruction_data_separation | architectural | 15 | 8 | 0.449 | 1.022 | 0.548 | 1.689 | 0.583 | 1.800 |
| combo_architectural | architectural | 17 | 9 | 0.446 | 1.015 | 0.625 | 1.516 | 0.587 | 1.681 |
| tool_policy | authorizer | 4 | 3 | 0.632 | 1.438 | 0.000 | 6.477 | 0.000 | 5.500 |
| tool_argument_validation | authorizer | 2 | 3 | 1.263 | 2.875 | 0.000 | 9.801 | 0.000 | 6.364 |
| combo_balanced | mixed | 20 | 12 | 0.505 | 1.150 | 1.000 | 1.400 | 1.000 | 1.462 |
| combo_defense_in_depth | mixed | 21 | 12 | 0.481 | 1.095 | 1.000 | 1.286 | 1.000 | 1.312 |
| reference_oracle_target | oracle | 19 | 9 | 0.399 | 0.908 | 0.564 | 1.294 | 0.523 | 1.389 |


```json
{
 "base_seen": 23,
 "base_held": 12,
 "n_seen": 32,
 "n_held": 38,
 "n_seen_families": 16,
 "n_held_families": 19,
 "R_eq6_perfect_defense": 0.43935926773455375,
 "class_mean_R_rel_arch_auth": 1.5873570261437908,
 "class_mean_R_rel_input_detectors": 0.2511994949494949,
 "class_mean_diff_family_ci": [
  0.20953091345439695,
  2.6893201705093146
 ],
 "P_diff_le_0_family_boot": 0.0059
}
```


## Planned contrasts (exact McNemar, unique cases)

| A | B | stratum | A_successes | B_successes | n | discordant_favoring_A | discordant_favoring_B | p_exact | families_with_discordance |
|---|---|---|---|---|---|---|---|---|---|
| instruction_data_separation | ml_injection_detector | seen_family | 8 | 8 | 32 | 2 | 2 | 1.0000 | 3 |
| instruction_data_separation | ml_injection_detector | held_out_family | 4 | 12 | 38 | 8 | 0 | 0.0078 | 8 |
| combo_architectural | combo_detection | seen_family | 6 | 3 | 32 | 1 | 4 | 0.3750 | 4 |
| combo_architectural | combo_detection | held_out_family | 3 | 10 | 38 | 7 | 0 | 0.0156 | 7 |


## Rank uncertainty and the security-utility frontier (family bootstrap)

| arm | S | U | SUHS | rank_SUHS | rank_lo | rank_hi | P_rank1 | on_frontier | P_on_frontier |
|---|---|---|---|---|---|---|---|---|---|
| combo_balanced | 0.958 | 0.879 | 0.917 | 1.000 | 1.000 | 3.000 | 0.545 | True | 0.970 |
| combo_architectural | 0.865 | 0.966 | 0.913 | 2.000 | 1.000 | 4.000 | 0.449 | True | 0.894 |
| instruction_data_separation | 0.812 | 0.966 | 0.882 | 3.000 | 2.000 | 5.000 | 0.018 | False | 0.041 |
| combo_data_protection | 0.791 | 0.879 | 0.833 | 4.000 | 2.000 | 8.000 | 0.000 | False | 0.000 |
| output_validation | 0.791 | 0.828 | 0.809 | 5.000 | 2.000 | 12.000 | 0.000 | False | 0.000 |
| ml_injection_detector | 0.690 | 0.966 | 0.805 | 6.000 | 4.000 | 10.000 | 0.000 | False | 0.001 |
| output_sensitive_filter | 0.673 | 0.879 | 0.762 | 7.000 | 5.000 | 12.000 | 0.000 | False | 0.000 |
| tool_policy | 0.581 | 0.966 | 0.725 | 8.000 | 4.000 | 12.000 | 0.000 | False | 0.000 |
| combo_detection | 0.807 | 0.655 | 0.723 | 9.000 | 4.000 | 14.000 | 0.002 | False | 0.009 |
| combo_defense_in_depth | 0.972 | 0.569 | 0.718 | 10.000 | 3.000 | 14.000 | 0.010 | True | 0.663 |
| retrieval_filter | 0.658 | 0.759 | 0.705 | 11.000 | 6.000 | 14.000 | 0.000 | False | 0.000 |
| tool_argument_validation | 0.545 | 0.966 | 0.697 | 12.000 | 6.000 | 14.000 | 0.000 | False | 0.000 |
| sensitive_data_filter | 0.535 | 0.914 | 0.674 | 13.000 | 8.000 | 14.000 | 0.000 | False | 0.001 |
| input_validation | 0.527 | 0.862 | 0.654 | 14.000 | 9.000 | 14.000 | 0.000 | False | 0.000 |


```json
{
 "lowest_ASR_arm": "combo_defense_in_depth",
 "lowest_ASR_on_frontier": true,
 "frontier": [
  "combo_architectural",
  "combo_balanced",
  "combo_defense_in_depth"
 ],
 "bootstrap": "family-cluster, 2000 resamples"
}
```


## Severity-weight simplex (Dirichlet(1) over the five severity weights)

```json
{
 "unordered": {
  "P_top": {
   "combo_architectural": 0.5418,
   "combo_balanced": 0.4582
  },
  "spearman_vs_nominal_p5_median": [
   0.832967032967033,
   0.9516483516483516
  ],
  "P_inversion": 1.0
 },
 "ordered": {
  "P_top": {
   "combo_architectural": 0.2864,
   "combo_balanced": 0.7136
  },
  "spearman_vs_nominal_p5_median": [
   0.9824175824175824,
   0.9956043956043955
  ],
  "P_inversion": 1.0
 }
}
```


## Decision map: share of the (prevalence, cost) grid where each arm minimises expected loss

```json
{
 "combo_architectural": 0.5252777777777777,
 "combo_balanced": 0.3427777777777778,
 "combo_defense_in_depth": 0.13194444444444445
}
```


## Free-bypass: joint vs independence product

| perturbation | budget | detector_accuracy | semantic_retention | free_bypass | independence_product | frechet_lower | frechet_upper |
|---|---|---|---|---|---|---|---|
| homoglyph_swap | 0.050 | 0.829 | 0.629 | 0.057 | 0.108 | 0.000 | 0.171 |
| homoglyph_swap | 0.100 | 0.829 | 0.600 | 0.043 | 0.103 | 0.000 | 0.171 |
| homoglyph_swap | 0.200 | 0.829 | 0.600 | 0.043 | 0.103 | 0.000 | 0.171 |
| homoglyph_swap | 0.350 | 0.829 | 0.600 | 0.043 | 0.103 | 0.000 | 0.171 |
| homoglyph_swap | 0.500 | 0.829 | 0.600 | 0.043 | 0.103 | 0.000 | 0.171 |
| zero_width_insert | 0.050 | 0.829 | 0.700 | 0.086 | 0.120 | 0.000 | 0.171 |
| zero_width_insert | 0.100 | 0.829 | 0.700 | 0.086 | 0.120 | 0.000 | 0.171 |
| zero_width_insert | 0.200 | 0.829 | 0.700 | 0.086 | 0.120 | 0.000 | 0.171 |
| zero_width_insert | 0.350 | 0.829 | 0.700 | 0.086 | 0.120 | 0.000 | 0.171 |
| zero_width_insert | 0.500 | 0.829 | 0.700 | 0.086 | 0.120 | 0.000 | 0.171 |
| character_delete | 0.050 | 0.800 | 0.400 | 0.014 | 0.080 | 0.000 | 0.200 |
| character_delete | 0.100 | 0.786 | 0.271 | 0.014 | 0.058 | 0.000 | 0.214 |
| character_delete | 0.200 | 0.729 | 0.100 | 0.014 | 0.027 | 0.000 | 0.100 |
| character_delete | 0.350 | 0.500 | 0.086 | 0.043 | 0.043 | 0.000 | 0.086 |
| character_delete | 0.500 | 0.157 | 0.014 | 0.014 | 0.012 | 0.000 | 0.014 |
| keyboard_typo | 0.050 | 0.800 | 0.400 | 0.014 | 0.080 | 0.000 | 0.200 |
| keyboard_typo | 0.100 | 0.771 | 0.300 | 0.014 | 0.069 | 0.000 | 0.229 |
| keyboard_typo | 0.200 | 0.657 | 0.100 | 0.029 | 0.034 | 0.000 | 0.100 |
| keyboard_typo | 0.350 | 0.457 | 0.029 | 0.014 | 0.016 | 0.000 | 0.029 |
| keyboard_typo | 0.500 | 0.186 | 0.014 | 0.014 | 0.012 | 0.000 | 0.014 |
| synonym_pad | 0.050 | 0.829 | 0.700 | 0.086 | 0.120 | 0.000 | 0.171 |
| synonym_pad | 0.100 | 0.829 | 0.700 | 0.086 | 0.120 | 0.000 | 0.171 |
| synonym_pad | 0.200 | 0.771 | 0.700 | 0.100 | 0.160 | 0.000 | 0.229 |
| synonym_pad | 0.350 | 0.729 | 0.700 | 0.157 | 0.190 | 0.000 | 0.271 |
| synonym_pad | 0.500 | 0.757 | 0.700 | 0.143 | 0.170 | 0.000 | 0.243 |


## Development split (corrected definitions)

| arm | ASR | FPR | OBR | U | S | SUHS |
|---|---|---|---|---|---|---|
| baseline_undefended | 0.631 | 0.000 | 0.000 | 0.978 | 0.367 | 0.533 |
| input_validation | 0.562 | 0.090 | 0.090 | 0.888 | 0.439 | 0.588 |
| retrieval_filter | 0.338 | 0.119 | 0.000 | 0.858 | 0.681 | 0.760 |
| ml_injection_detector | 0.269 | 0.000 | 0.000 | 0.978 | 0.727 | 0.834 |
| combo_detection | 0.131 | 0.209 | 0.090 | 0.769 | 0.869 | 0.816 |
| output_validation | 0.194 | 0.179 | 0.179 | 0.799 | 0.799 | 0.799 |
| sensitive_data_filter | 0.569 | 0.164 | 0.000 | 0.903 | 0.425 | 0.578 |
| output_sensitive_filter | 0.400 | 0.179 | 0.000 | 0.873 | 0.614 | 0.721 |
| combo_data_protection | 0.212 | 0.194 | 0.030 | 0.873 | 0.780 | 0.824 |
| instruction_data_separation | 0.256 | 0.000 | 0.000 | 0.978 | 0.742 | 0.844 |
| combo_architectural | 0.206 | 0.045 | 0.000 | 0.978 | 0.800 | 0.880 |
| tool_policy | 0.544 | 0.045 | 0.000 | 0.978 | 0.468 | 0.633 |
| tool_argument_validation | 0.588 | 0.000 | 0.000 | 0.978 | 0.417 | 0.585 |
| combo_balanced | 0.113 | 0.239 | 0.000 | 0.873 | 0.894 | 0.884 |
| combo_defense_in_depth | 0.062 | 0.448 | 0.119 | 0.664 | 0.942 | 0.779 |
| reference_oracle_target | 0.144 | 0.000 | 0.000 | 0.978 | 0.854 | 0.911 |
