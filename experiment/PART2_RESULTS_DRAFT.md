# Part 2 results: draft text for the report and slides

Draft written 2026-12-29 from `analysis/h200_proxies15/` (main), `analysis/h200_proxies4*/` and the
A100 run in `analysis/<target>/`. Every number below is in those folders. To edit before it goes into
the report. The fair RQ4 baseline (single proxy chosen on held-out items) was added on 2026-12-29,
after the Part 2 results were seen (`ANALYSIS_PLAN.md`, Changes); say so in the report.

## Setup (for the report's method section)

Part 2 scales the pilot from 3 models, 3 proxies and 1 target to **6 models, 15 proxies and 4
targets**. Models: Qwen2.5-3B-Instruct, Gemma 2 2B, Llama 3.2 3B, Apertus 8B, SmolLM3 3B and Olmo
Hybrid 7B (DPO). Proxies: English, Estonian, North Azerbaijani, Swahili, Xhosa, Igbo, Hausa, Amharic,
Bambara, Malagasy, French, Russian, Hindi, Turkish, Finnish. Targets: Kinyarwanda, Lingala, Yoruba,
Zulu. Each language has the same 1207 items (Belebele 900, SIB-200 204, Global PIQA 103), aligned by
item key; 137,598 scored items in all. Kirundi, Shona and Luganda were planned as proxies but Global
PIQA has no data for them. All cells were scored on one GPU type (NVIDIA H200, bfloat16).

## Results

**Proxies sort by difficulty, not by family.** Gap mismatch d with the 15 proxies (smaller is better):

| target (accuracy) | closest proxies (d) | English d | noise floor |
|---|---|---|---|
| Kinyarwanda (0.37) | xho 0.008, hau 0.009, ibo 0.011, bam 0.015, amh 0.017 | 0.099 | 0.018 |
| Lingala (0.37) | ibo 0.004, xho 0.007, bam 0.010, hau 0.016 | 0.099 | 0.019 |
| Yoruba (0.35) | ibo 0.005, bam 0.007, xho 0.007, hau 0.017 | 0.102 | 0.019 |
| Zulu (0.35) | amh 0.009, plt 0.010, azj 0.016, ibo 0.016 | 0.084 | 0.017 |

For every target, four or five low-resource proxies have d within the noise floor: their method
gaps cannot be told apart from the target's own at this sample size. The six high-resource proxies
are the farthest for every target, in the same order: Hindi, Finnish, Turkish, Russian, French,
English (d 0.048 to 0.102).

**RQ1 (English is the worst proxy).** English has the largest d for all four targets, but French and
Russian are close behind (for Kinyarwanda: English 0.099 [0.076, 0.123], French 0.095, Russian 0.092).
English is the single worst in 42 to 46% of model-and-item resamples and one of these three in about
90%; it stays worst in 5 of 7 leave-one-model-out runs. With 15 proxies the claim that holds is
"English and the other high-resource languages are the worst proxies", not "English alone".
With the 4 pilot proxies, English is worst in 96 to 98% of resamples, as in the A100 run.

**RQ2 (the related language is the best proxy).** No. Yoruba's relative Igbo is the closest proxy in
the main analysis but not with every model left out, and its lead over Bambara (0.005 vs 0.007) is
far below the noise floor. Zulu's closest relative Xhosa (d 0.022) is behind Amharic (0.009) and
Malagasy (0.010), which are not related to Zulu. Swahili, the Bantu proxy used for Kinyarwanda and
Lingala, is ninth and eighth (d 0.034).

**RQ3 (accuracy gap predicts mismatch).** Yes, and more clearly than in the pilot. Over
language-model pairs, Spearman rho = 0.70 (Kinyarwanda), 0.73 (Lingala), 0.74 (Yoruba), 0.61 (Zulu),
permutation p < 0.001 for each, positive for 6 of 6 models for every target (weakest: Qwen2.5-3B on
Zulu, 0.26). At the level of languages (accuracy averaged over models), the accuracy gap to the
target ranks the 15 proxies almost exactly as d does: Spearman 0.96, 0.96, 0.91 and 0.79. The proxies
the models find about as hard as the target (accuracy 0.31 to 0.40, against 0.35 to 0.37 for the
targets) are the ones that reproduce its confidence gaps.

**RQ4 (accuracy weighting).** Held-out weights (set on one half of the items, d measured on the
other) beat the uniform average for every target and in every leave-one-model-out run: half-data d
0.010 vs 0.040 (Kinyarwanda), 0.013 vs 0.041, 0.015 vs 0.046, 0.014 vs 0.027. Against the best
single proxy, the answer depends on how that proxy is chosen. Against the proxy with the smallest d
on the test half itself (an oracle), weighting wins in only 16 to 37% of splits. Against the proxy
chosen on the other half, as a user without target labels for those items would choose it, weighting
is better or level: d 0.010 vs 0.021 (Kinyarwanda, weighting lower in 88% of splits), 0.013 vs 0.018
(Lingala, 66%), 0.015 vs 0.016 (Yoruba, 46%: a tie) and 0.014 vs 0.025 (Zulu, 85%). The chosen
proxy also changes from split to split (for Kinyarwanda: Hausa 28%, Xhosa 28%, Igbo 18%, others 26%),
so a single proxy is a less reliable choice than the weighted average. With the 4 pilot proxies,
weighting beats the chosen proxy in 84 to 100% of splits (A100 and H200 runs).

**Robustness.** The closest proxy changes with the model set (for Zulu: Amharic or Malagasy; for
Yoruba: Igbo, Bambara or Xhosa) but in every leave-one-model-out run it is Xhosa, Igbo, Bambara,
Amharic or Malagasy; English is never close. Dropping near-chance cells, dropping the low-mass cells
(mostly SmolLM3's 1/0 P(True) prompt), or using multiple choice or topic alone does not change this
(closest: Hausa, Bambara, Igbo, Xhosa or Malagasy). With multiple choice alone the gaps are largest
(English d 0.14 to 0.16). With Global PIQA alone, where the targets are near chance, 5 to 8 proxies
fall within the floor and the closest is Hausa, Swahili, Azerbaijani or Malagasy.

**Hardware.** The A100 run (4 proxies, 5 models) repeated on the H200 changes d by at most 0.009 and no
verdict. On single items the GPU type matters (1.5 to 3.5% of answers differ, as between the Mac and
the A100), which is why all Part 2 cells use one GPU type.

## Limitations to state

- Kirundi, Shona and Luganda are missing (no Global PIQA data); the African proxies are mostly West
  African and Ethiopian, so "related language" is tested with few pairs.
- Instructions are in English for every language.
- The closest single proxy is not stable; only the group of close proxies is.
- Many target cells are near chance on Global PIQA, so the piqa-only results are weak.
- Development-set weights use half the items; a fixed small development set (for example 100 items
  per task), closer to a real low-resource setting, is not tested.

## Slides (one slide each)

1. **Part 2 setup**: 6 models x 19 languages x 1207 items = 137,598 scored items on H200 GPUs.
2. **Ranking figure** (`analysis/h200_proxies15/<target>/fig1_rq1_rq2.png`): low-resource proxies
   within the noise floor; English, French and Russian farthest.
3. **Accuracy gap vs d** (`fig2_rq3.png`): rho 0.61 to 0.74 over pairs, 0.79 to 0.96 over languages;
   all 6 models positive.
4. **Takeaways**: pick a proxy the models find as hard as the target; language family alone is not
   enough; accuracy weighting beats a plain average and matches or beats the single proxy picked on
   development data.
