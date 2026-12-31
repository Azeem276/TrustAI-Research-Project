# Figures cited by the technical report

These are the five figures referenced by number in
[`../../TECHNICAL_REPORT.md`](../../TECHNICAL_REPORT.md) (Appendix E). They are
copies of the generated artefacts under `reports/figures/`, committed so the
report is readable on GitHub without running anything.

| File | Report figure | Source function |
|---|---|---|
| `fig1_security_utility_tradeoff.png` | Figure 1 | `figures.plot_security_utility_tradeoff` |
| `fig2_generalisation_by_stratum.png` | Figure 2 | `figures.plot_generalisation_by_stratum` |
| `fig3_asr_by_category.png` | Figure 3 | `figures.plot_asr_by_category` |
| `fig4_defense_effectiveness.png` | Figure 4 | `figures.plot_defense_effectiveness` |
| `fig5_ml_detector_robustness.png` | Figure 5 | `figures.plot_adversarial_robustness` |

All five come from experiment `exp-391ccf5868df` — the frozen test split, config
hash `6b9d02c4d744eed6`, dataset digest `50bf89bc406a37a0…`.

## Regenerating

```bash
python scripts/run_benchmark.py --config configs/final.yaml --robustness
python scripts/generate_report.py --robustness
cp reports/figures/security_utility_tradeoff.png paper/figures/fig1_security_utility_tradeoff.png
cp reports/figures/generalisation_by_stratum.png paper/figures/fig2_generalisation_by_stratum.png
cp reports/figures/asr_by_category.png           paper/figures/fig3_asr_by_category.png
cp reports/figures/defense_effectiveness.png     paper/figures/fig4_defense_effectiveness.png
cp reports/figures/ml_detector_robustness.png    paper/figures/fig5_ml_detector_robustness.png
```

Every rate axis is fixed to `[0, 1]` rather than scaled to the data, so two
figures from different runs are visually comparable and a small effect cannot be
made to look large by axis choice.
