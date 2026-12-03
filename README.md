# Gaussian fuzzy disturbance derivative recovery

## Manuscripts

- [manuscript_v11 PDF](manuscript/manuscript_v11.pdf) and [TeX source](manuscript/manuscript_v11.tex)

## Reproduction

Install `reproduction/requirements.txt`. Run `python reproduction/check_results.py --output reproduction/results` to check the supplied records, including the 17-reading example and the deterministic experiments. To regenerate those studies, run `python reproduction/run_studies.py --workers 8 --output replay/results --figures replay/figures` and check `replay/results` with the same checker.

Run `python reproduction/count_paired_wins.py` to recover the two banks' Table II win counts from the 1,600 supplied Monte Carlo records. The maximum-error columns use the prescribed patterns recorded in `reproduction/results/affine18_comparison.csv`.

[License scope](LICENSE-SCOPE.md)
