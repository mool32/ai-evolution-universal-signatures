# Universal Statistical Signatures of Evolution in AI Architectures

Data and code for: **Serbanescu T (2025) "Universal statistical signatures of evolution in artificial intelligence architectures."**

## Abstract

We test whether AI architectural evolution obeys the same statistical laws as biological evolution. Compiling 935 ablation experiments from 161 publications, we show that the distribution of fitness effects (DFE) of architectural modifications matches biological DFEs across multiple organisms, that architectural diversification follows logistic dynamics with punctuated equilibria matching paleontological radiation patterns, and that 14 architectural traits were independently invented 3-5 times in parallel with biological convergences.

## Repository Structure

```
paper/
  main.tex                    # Main manuscript (LaTeX)
  supplement.tex              # Supplementary materials
  figures/                    # Publication figures (PDF)
    Fig1_DFE.pdf
    Fig2_Stratification.pdf
    Fig3_Diversification.pdf
    Fig4_Convergence_Lineage.pdf

data/
  dataset_S1_ablation_experiments.csv   # Full dataset (935 ablation experiments)
  h3_diversification_data.json          # Architectural diversity + paleontological data
  expanded_ablation_data.csv            # Manually curated subset (140 experiments)

scripts/
  final_figures.py             # Generates all publication figures
  analyze_h5_convergence.py    # Convergence analysis (H5)
  collect_h3_data.py           # Collects diversification data (H3)
  analyze_h3.py                # Diversification analysis
  extract_batch.py             # LLM-based ablation extraction pipeline
  scrape_arxiv_v2.py           # arXiv paper discovery
```

## Reproducing Results

### Requirements

```bash
pip install numpy pandas scipy matplotlib anthropic
```

### Generate all figures

```bash
python scripts/final_figures.py
```

This reads from `data/` and produces `figures/Fig1-Fig4*.pdf`.

### Dataset

`data/dataset_S1_ablation_experiments.csv` contains 935 rows with columns:

| Column | Description |
|--------|-------------|
| paper | Paper name/title |
| year | Publication year |
| domain | ML domain (CV, NLP, Audio, Other) |
| base_model | Full/best model name |
| metric_name | Performance metric used |
| ablation_description | What was changed/removed |
| base_metric | Baseline performance value |
| ablation_metric | Performance after ablation |
| delta_relative | Relative fitness effect: (ablated - base) / |base| |
| mutation_type | major (component removal), minor (hyperparameter), intermediate (replacement) |
| source | manual_curation or llm_extraction |
| arxiv_id | arXiv identifier (API-extracted papers) |

### Data collection pipeline

To extend the dataset or reproduce the extraction:

1. **Find candidate papers**: `python scripts/scrape_arxiv_v2.py`
2. **Extract ablation data**: `python scripts/extract_batch.py` (requires ANTHROPIC_API_KEY)
3. **Collect paleontological data**: `python scripts/collect_h3_data.py` (queries PBDB API)

## Citation

```bibtex
@article{serbanescu2025evolution,
  title={Universal statistical signatures of evolution in artificial intelligence architectures},
  author={Serbanescu, Theodor},
  year={2025},
  journal={Preprint}
}
```

## Related Work

This is Paper 2 in a series:
- **Paper 1**: "The Oracle's Fingerprint: Correlated AI Forecasting Errors and the Limits of Bias Transmission" — shows LLMs inherited human cognitive biases
- **Paper 2**: This paper — shows AI architectures evolve with biological statistical signatures
- Together they describe a coevolutionary system between human researchers and AI

## License

Data and code: MIT License. The ablation data are derived from published papers; original papers retain their respective copyrights.
