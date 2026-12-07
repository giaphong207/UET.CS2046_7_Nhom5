# SHAP v2 observed validation benchmark results

Per-run comparisons use 16-permutation seed-mean attribution array as reference, not truth. RMSE compares all row-feature attribution values; Spearman compares mean absolute importance vectors. Pairwise stability compares seed pairs. Times are measured explanation time for 20 rows and process wall time; RSS is isolated process peak including setup/warmup. Residual is max absolute additivity residual over 20 rows. Effective counts summarize all 20 rows. Aggregated ranking averages seed importance, not the reference attribution array.

## B3

### 1 permutations

Aggregated top-5: BMI, GenHlth, HighBP, Age, HighChol.
Ordered top-10: BMI, GenHlth, HighBP, Age, HighChol, HvyAlcoholConsump, Sex, Income, DiffWalk, HeartDiseaseorAttack.
Aggregate vs 16: top-5 overlap 5/5; top-10 overlap 10/10; ordered top-10 equal True.

| Seed | top-5 / top-10 overlap vs reference | ordered top-10 equal | RMSE vs reference | Spearman vs reference | max abs residual | effective permutation range | measured seconds | process wall seconds | peak RSS bytes |
|---|---|---|---|---|---|---|---|---|---|
| 11 | 5/5, 10/10 | True | 0.002168732352 | 0.9974025974 | 1.110223025e-16 | 1–1 | 0.171341 | 6.142142 | 545173504 |
| 23 | 5/5, 10/10 | True | 0.001839901904 | 0.9974025974 | 1.110223025e-16 | 1–1 | 0.186202 | 6.081748 | 545034240 |
| 47 | 5/5, 10/10 | True | 0.001801929698 | 0.9987012987 | 1.110223025e-16 | 1–1 | 0.210525 | 6.875562 | 545406976 |

| Seed pair | attribution RMSE | Spearman | top-5 overlap | top-10 overlap | ordered top-10 equal |
|---|---|---|---|---|---|
| 11–23 | 0.003226280813 | 0.9974025974 | 5/5 | 10/10 | True |
| 11–47 | 0.002687017452 | 0.9948051948 | 5/5 | 10/10 | True |
| 23–47 | 0.002614220314 | 0.9961038961 | 5/5 | 10/10 | True |

### 4 permutations

Aggregated top-5: BMI, GenHlth, HighBP, Age, HighChol.
Ordered top-10: BMI, GenHlth, HighBP, Age, HighChol, HvyAlcoholConsump, Sex, Income, DiffWalk, HeartDiseaseorAttack.
Aggregate vs 16: top-5 overlap 5/5; top-10 overlap 10/10; ordered top-10 equal True.

| Seed | top-5 / top-10 overlap vs reference | ordered top-10 equal | RMSE vs reference | Spearman vs reference | max abs residual | effective permutation range | measured seconds | process wall seconds | peak RSS bytes |
|---|---|---|---|---|---|---|---|---|---|
| 11 | 5/5, 10/10 | True | 0.0008416863477 | 0.9987012987 | 1.110223025e-16 | 4–4 | 0.663792 | 7.998693 | 545103872 |
| 23 | 5/5, 10/10 | True | 0.0009992399323 | 1 | 1.110223025e-16 | 4–4 | 0.670348 | 8.471699 | 544620544 |
| 47 | 5/5, 10/10 | True | 0.001009265904 | 0.9987012987 | 4.163336342e-17 | 4–4 | 0.693631 | 7.299064 | 545316864 |

| Seed pair | attribution RMSE | Spearman | top-5 overlap | top-10 overlap | ordered top-10 equal |
|---|---|---|---|---|---|
| 11–23 | 0.001430078289 | 0.9987012987 | 5/5 | 10/10 | True |
| 11–47 | 0.001335095038 | 0.9974025974 | 5/5 | 10/10 | True |
| 23–47 | 0.001314681069 | 0.9987012987 | 5/5 | 10/10 | True |

### 16 permutations

Aggregated top-5: BMI, GenHlth, HighBP, Age, HighChol.
Ordered top-10: BMI, GenHlth, HighBP, Age, HighChol, HvyAlcoholConsump, Sex, Income, DiffWalk, HeartDiseaseorAttack.
Aggregate vs 16: top-5 overlap 5/5; top-10 overlap 10/10; ordered top-10 equal True.

| Seed | top-5 / top-10 overlap vs reference | ordered top-10 equal | RMSE vs reference | Spearman vs reference | max abs residual | effective permutation range | measured seconds | process wall seconds | peak RSS bytes |
|---|---|---|---|---|---|---|---|---|---|
| 11 | 5/5, 10/10 | True | 0.0004303824148 | 0.9987012987 | 1.110223025e-16 | 16–16 | 2.587176 | 8.668727 | 545542144 |
| 23 | 5/5, 10/10 | True | 0.0003990329003 | 1 | 1.110223025e-16 | 16–16 | 2.621135 | 8.750753 | 544759808 |
| 47 | 5/5, 10/10 | True | 0.0003845882695 | 0.9974025974 | 1.110223025e-16 | 16–16 | 2.593216 | 8.704190 | 544866304 |

| Seed pair | attribution RMSE | Spearman | top-5 overlap | top-10 overlap | ordered top-10 equal |
|---|---|---|---|---|---|
| 11–23 | 0.0007355300265 | 0.9987012987 | 5/5 | 10/10 | True |
| 11–47 | 0.000712072373 | 0.9987012987 | 5/5 | 10/10 | True |
| 23–47 | 0.0006550127954 | 0.9974025974 | 5/5 | 10/10 | True |

## A3-10

### 1 permutations

Aggregated top-5: GenHlth, BMI, HighBP, Age, HighChol.
Ordered top-10: GenHlth, BMI, HighBP, Age, HighChol, HvyAlcoholConsump, Sex, HeartDiseaseorAttack, DiffWalk, CholCheck.
Aggregate vs 16: top-5 overlap 5/5; top-10 overlap 10/10; ordered top-10 equal False.

| Seed | top-5 / top-10 overlap vs reference | ordered top-10 equal | RMSE vs reference | Spearman vs reference | max abs residual | effective permutation range | measured seconds | process wall seconds | peak RSS bytes |
|---|---|---|---|---|---|---|---|---|---|
| 11 | 5/5, 10/10 | True | 0.006259607664 | 1 | 5.551115123e-17 | 1–1 | 0.113845 | 6.246262 | 545177600 |
| 23 | 5/5, 10/10 | False | 0.007175429264 | 0.9878787879 | 5.551115123e-17 | 1–1 | 0.113883 | 6.202808 | 545062912 |
| 47 | 5/5, 10/10 | False | 0.006270350359 | 0.9878787879 | 5.551115123e-17 | 1–1 | 0.115121 | 6.278625 | 544940032 |

| Seed pair | attribution RMSE | Spearman | top-5 overlap | top-10 overlap | ordered top-10 equal |
|---|---|---|---|---|---|
| 11–23 | 0.009537946358 | 0.9878787879 | 5/5 | 10/10 | False |
| 11–47 | 0.007151916623 | 0.9878787879 | 5/5 | 10/10 | False |
| 23–47 | 0.009788912408 | 0.9757575758 | 5/5 | 10/10 | False |

### 4 permutations

Aggregated top-5: GenHlth, BMI, HighBP, Age, HighChol.
Ordered top-10: GenHlth, BMI, HighBP, Age, HighChol, HvyAlcoholConsump, Sex, DiffWalk, HeartDiseaseorAttack, CholCheck.
Aggregate vs 16: top-5 overlap 5/5; top-10 overlap 10/10; ordered top-10 equal True.

| Seed | top-5 / top-10 overlap vs reference | ordered top-10 equal | RMSE vs reference | Spearman vs reference | max abs residual | effective permutation range | measured seconds | process wall seconds | peak RSS bytes |
|---|---|---|---|---|---|---|---|---|---|
| 11 | 5/5, 10/10 | True | 0.005076555399 | 1 | 5.551115123e-17 | 4–4 | 0.419801 | 6.579275 | 545480704 |
| 23 | 5/5, 10/10 | False | 0.003729108635 | 0.9878787879 | 5.551115123e-17 | 4–4 | 0.411768 | 6.504413 | 545230848 |
| 47 | 5/5, 10/10 | True | 0.003563758803 | 1 | 5.551115123e-17 | 4–4 | 0.418779 | 6.586486 | 544956416 |

| Seed pair | attribution RMSE | Spearman | top-5 overlap | top-10 overlap | ordered top-10 equal |
|---|---|---|---|---|---|
| 11–23 | 0.006276307557 | 0.9878787879 | 5/5 | 10/10 | False |
| 11–47 | 0.005414253812 | 1 | 5/5 | 10/10 | True |
| 23–47 | 0.005340668054 | 0.9878787879 | 5/5 | 10/10 | False |

### 16 permutations

Aggregated top-5: GenHlth, BMI, HighBP, Age, HighChol.
Ordered top-10: GenHlth, BMI, HighBP, Age, HighChol, HvyAlcoholConsump, Sex, DiffWalk, HeartDiseaseorAttack, CholCheck.
Aggregate vs 16: top-5 overlap 5/5; top-10 overlap 10/10; ordered top-10 equal True.

| Seed | top-5 / top-10 overlap vs reference | ordered top-10 equal | RMSE vs reference | Spearman vs reference | max abs residual | effective permutation range | measured seconds | process wall seconds | peak RSS bytes |
|---|---|---|---|---|---|---|---|---|---|
| 11 | 5/5, 10/10 | True | 0.001298604976 | 1 | 1.110223025e-16 | 16–16 | 1.622645 | 7.808185 | 545406976 |
| 23 | 5/5, 10/10 | True | 0.001392145664 | 1 | 5.551115123e-17 | 16–16 | 1.687851 | 7.777544 | 545034240 |
| 47 | 5/5, 10/10 | True | 0.001160346886 | 1 | 5.551115123e-17 | 16–16 | 1.606907 | 7.764724 | 545288192 |

| Seed pair | attribution RMSE | Spearman | top-5 overlap | top-10 overlap | ordered top-10 equal |
|---|---|---|---|---|---|
| 11–23 | 0.002429502824 | 1 | 5/5 | 10/10 | True |
| 11–47 | 0.002031622507 | 1 | 5/5 | 10/10 | True |
| 23–47 | 0.002209654727 | 1 | 5/5 | 10/10 | True |

