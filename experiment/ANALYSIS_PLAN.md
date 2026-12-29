# Analysis plan for Part 2

Written 2026-12-28, before Part 2 data exists. Everything below is fixed from the pilot. Once Part 2
runs start, change it only with a dated note under "Changes", giving the reason.

## Fixed choices

1. **Methods.** M1 answer-letter probability (`conf_logprob`), M2 P(True) with the 1/0 wording
   (`conf_ptrue_01`), M3 verbalized confidence (`conf_verbal`). The A/B and True/False P(True)
   wordings are recorded but not reported. The 1/0 wording was chosen in the pilot because the A/B
   score followed the proposed letter; that reason is stated in the report.
2. **Quality score.** Error AUROC per model × task × language cell, then the plain mean over cells
   for a language. Every task counts the same, whatever its number of items.
3. **Gap mismatch.** d(S) = mean over the 3 method pairs of |g_S − g_T| (Eq. 1 in the report).
4. **Same ranking.** Every one of the 3 gaps has the same sign in S and T.
5. **Noise floor.** 95th percentile of d between the target on all items and the target on items
   resampled within each task (1000 resamples, seed 42). A proxy "matches" only if d is at or below it.
6. **Weights (RQ4).** w ∝ 0.5^(|acc_S − acc_T| / 5 points), for languages and for language–model
   pairs. The target accuracy comes from **development items only**, never the items d is measured on.
7. **Uncertainty.** Main intervals come from resampling models and items together
   (`robustness.py`, section 3). The item-only bootstrap of `analyze.py` is reported too, labelled as such.
8. **Required checks, reported whatever they show.** Leave one model out; near-chance cells dropped;
   each task alone; held-out weights. A claim goes in the abstract only if it holds in the main
   analysis and in leave one model out.
9. **Near chance.** A cell is near chance if accuracy minus its 95% Wald half-width is at or below
   1 / number of options. Such cells stay in the main analysis and are dropped in a sensitivity check.
10. **RQ3.** Spearman ρ between accuracy gap and d over language–model pairs, with a permutation
    p-value (10000 permutations), overall and per model.
11. **Prompt date.** Llama 3.2, Apertus and SmolLM3 templates write the current date into the system
    prompt; `scoring.chat_prompt` fixes it to 2026-01-01 (`FIXED_DATE`), so prompts do not depend on
    the day of scoring. The pilot Llama cells were scored with their own run date. All pilot models are
    rescored on Rocket (`RESCORE_PILOT=1`): the 20-item test showed 1-4% of answers differ between the
    pilot hardware and Rocket, so all cells come from one GPU type and software stack. Part 2 (15
    proxies) is scored on H200 GPUs for every cell; see Changes.
12. **Verbalized parsing.** At most 24 new tokens; the number is the first "N%" or number after
    "confidence", else the first whole number from 0 to 100. Identical to the pilot parser on all 18105
    pilot rows. A model whose verbal answers parse for under 90% of items in a cell is reported as such.
13. **Low mass.** A cell where the mean answer-token mass of a main method's prompt (letter or 1/0) is
    below 0.90 stays in the main analysis, with P(True) = P(1) / (P(1) + P(0)); `robustness.py` reports
    the analysis without such cells (`drop_low_mass_cells`). SmolLM3's 1/0 prompt is below 0.90 in every
    cell of the 20-item test, so this check also shows whether SmolLM3 drives the results.

## Open decisions (team to settle before Part 2 runs)

- Size of the development split for the weights: half of the items, as in `robustness.py`, or a
  fixed small set (for example 100 items per task), which is closer to what a real target would have.
- Whether a Part 2 language missing a task (Global PIQA does not cover every language) is dropped,
  or kept with the tasks it has.
- Whether 4-bit quantised models count as the same model family as the bfloat16 pilot models.

## Changes

- 2026-12-28: full run with the 4 pilot proxies (eng est azj swa), 4 targets, 5 models; all models
  rescored on Rocket (item 11). Results in `analysis/<target>/` and `analysis/SUMMARY.md`.
- 2026-12-29: proxies extended to the 15 promised in the intermediate report: the 4 pilot proxies plus
  Xhosa, Igbo, Hausa, Amharic, Bambara, Malagasy, French, Russian, Hindi, Turkish, Finnish
  (`data.PROXIES`). Kirundi, Shona and Luganda were planned but Global PIQA has no data for them.
  Olmo Hybrid 7B (`allenai/Olmo-Hybrid-Instruct-DPO-7B`) added as the sixth model. RQ2 related proxy:
  kin=swa, lin=swa, yor=ibo, zul=xho (Xhosa is also Bantu, so for kin and lin Swahili is one of two
  Bantu proxies; to confirm). The 4-proxy results stay as reported, labelled as such.
- 2026-12-29: Part 2 scored on H200 GPUs (6 models x 19 languages, `output_h200/all_items.csv`),
  because the single A100 80 GB node was fully booked. The 20-item test showed H200 vs A100 answers
  differ on 1.5-3.5% of items, so every Part 2 cell, targets included, was scored on H200 rather than
  mixing GPU types. Hardware check: the A100 setup (4 proxies, 5 models) rerun on the H200 data gives
  the same verdicts, with d moving by at most 0.009 (`analysis/h200_proxies4_no_olmo/`).
- 2026-12-29, added after seeing the Part 2 results: a second baseline for RQ4's held-out check. The
  existing "best single proxy" is the smallest d on the test half itself, an oracle that gets harder to
  beat the more proxies there are (15 in Part 2). The new baseline picks the single proxy with the
  smallest d on the development half and scores it on the test half (`best_single_heldout`), the same
  information the held-out weights get. Both are reported; the new one uses no random numbers, so all
  earlier robustness results are unchanged.
