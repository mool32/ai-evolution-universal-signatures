[![arXiv](https://img.shields.io/badge/arXiv-2604.10571-b31b1b.svg)](https://arxiv.org/abs/2604.10571)
[![DOI](https://img.shields.io/badge/DOI-10.48550%2FarXiv.2604.10571-blue)](https://doi.org/10.48550/arXiv.2604.10571)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

# Universal statistical signatures of evolution in artificial intelligence architectures

**935 ablation experiments across 161 publications show that AI architectural evolution obeys the same quantitative laws as biological evolution**

Theodor Spiro | [ORCID 0009-0004-5382-9346](https://orcid.org/0009-0004-5382-9346) | tspiro@vaika.org

📄 **Preprint:** [arXiv:2604.10571](https://arxiv.org/abs/2604.10571) (April 2026)
🧮 **Main analysis script:** [`scripts/final_figures.py`](scripts/final_figures.py)
📦 **Manuscript source:** [`paper/main.tex`](paper/main.tex), [`paper/supplement.tex`](paper/supplement.tex)
📊 **Dataset:** [`data/dataset_S1_ablation_experiments.csv`](data/dataset_S1_ablation_experiments.csv) — 935 ablation experiments curated from 161 ML papers

---

## Brief Summary

We test whether AI architectural evolution obeys the same statistical laws as biological evolution. Compiling **935 ablation experiments from 161 publications**, the analysis demonstrates that:

1. **The distribution of fitness effects (DFE) of architectural modifications matches biological DFEs.** A heavy-tailed Student's *t* shape with 68% deleterious / 19% neutral / 13% beneficial for major ablations (*n* = 568), placing AI architecture between viral genomes and simple eukaryotes on the standard DFE spectrum.
2. **Shape matches fruit fly and yeast organisms quantitatively.** The elevated beneficial fraction (13% vs 1–6% typical for biological organisms) reflects the advantage of directed (research-driven) over random selection — not a different statistical law.
3. **Architectural origination follows logistic dynamics with punctuated equilibria and adaptive radiation into domain niches**, matching paleontological radiation patterns rather than uniform exponential growth.
4. **14 architectural traits were independently invented 3–5 times in parallel with biological convergences** (e.g. attention, residual connections, normalization layers — each a case of convergent evolution).
5. **Evolutionary statistics are fundamentally shaped by fitness-landscape topology, not by the underlying selection mechanism.** Random mutation under natural selection and directed mutation under engineering constraints produce the same statistical signatures because they explore landscapes of comparable ruggedness.

## Datasets

| Dataset | Source | N | Notes |
|---|---|---|---|
| `dataset_S1_ablation_experiments.csv` | LLM-extracted from 161 arXiv papers | 935 ablations | Major / intermediate / minor mutation categories |
| `expanded_ablation_data.csv` | Manually curated subset | 140 ablations | High-confidence subset for validation |
| `h3_diversification_data.json` | Combined ML diversity + Paleobiology DB | — | Architectural diversity time series + paleontological radiations |

## Repository structure

```
├── paper/
│   ├── main.tex                # Main manuscript (LaTeX)
│   ├── supplement.tex          # Supplementary materials
│   └── figures/                # Publication figures (PDF)
│       ├── Fig1_DFE.pdf
│       ├── Fig2_Stratification.pdf
│       ├── Fig3_Diversification.pdf
│       └── Fig4_Convergence_Lineage.pdf
├── data/
│   ├── dataset_S1_ablation_experiments.csv
│   ├── expanded_ablation_data.csv
│   └── h3_diversification_data.json
├── scripts/
│   ├── final_figures.py        # Generates all publication figures
│   ├── analyze_h5_convergence.py   # Convergence analysis (H5)
│   ├── analyze_h3.py           # Diversification dynamics (H3)
│   ├── collect_h3_data.py      # Pulls paleontological diversity from PBDB
│   ├── scrape_arxiv_v2.py      # arXiv paper discovery
│   └── extract_batch.py        # LLM-based ablation extraction pipeline
└── README.md
```

## Reproducing the analysis

```bash
git clone https://github.com/mool32/ai-evolution-universal-signatures.git
cd ai-evolution-universal-signatures
pip install numpy pandas scipy matplotlib anthropic

# Generate all four publication figures from the curated dataset (~1 min)
python scripts/final_figures.py
```

To extend the dataset (LLM-based extraction pipeline; requires `ANTHROPIC_API_KEY`):

```bash
python scripts/scrape_arxiv_v2.py    # find candidate ablation papers on arXiv
python scripts/extract_batch.py      # extract structured ablation records
python scripts/collect_h3_data.py    # pull comparable paleontological data from PBDB
```

## Dataset schema

`data/dataset_S1_ablation_experiments.csv` (935 rows):

| Column | Description |
|---|---|
| `paper` | Paper title |
| `year` | Publication year |
| `domain` | ML domain (CV / NLP / Audio / Other) |
| `base_model` | Full or best-reported model name |
| `metric_name` | Performance metric used in the paper |
| `ablation_description` | What was changed or removed |
| `base_metric` | Baseline performance value |
| `ablation_metric` | Performance after ablation |
| `delta_relative` | Relative fitness effect: `(ablated - base) / |base|` |
| `mutation_type` | `major` (component removal), `minor` (hyperparameter), `intermediate` (replacement) |
| `source` | `manual_curation` or `llm_extraction` |
| `arxiv_id` | arXiv identifier (where applicable) |

## Citation

```bibtex
@article{spiro2026aievolution,
  title  = {Universal statistical signatures of evolution in artificial intelligence architectures},
  author = {Spiro, Theodor},
  year   = {2026},
  eprint = {2604.10571},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi    = {10.48550/arXiv.2604.10571},
  url    = {https://arxiv.org/abs/2604.10571}
}
```

## Contact

Theodor Spiro — tspiro@vaika.org

## License

Code and curated data: MIT (see [LICENSE](LICENSE) when present). The underlying ablation records are derived from the source publications listed in `arxiv_id`; original papers retain their respective copyrights.
