# Gaussian fuzzy disturbance derivative recovery

## Manuscripts

- [manuscript_v11 PDF](manuscript/manuscript_v11.pdf) and [TeX source](manuscript/manuscript_v11.tex)

## Reproduction

Install `reproduction/requirements.txt`. Run `python reproduction/check_results.py --output reproduction/results` to check the supplied records, including the 17-reading example and Table II. To regenerate the studies, run `python reproduction/run_studies.py --workers 8 --output replay/results --figures replay/figures` and check `replay/results` with the same checker.

[License scope](LICENSE-SCOPE.md)
