# Chemobrain literature: text mining of PubMed abstracts

A reproducible Snakemake + Python pipeline for the bibliometric and text-mining analysis of a PubMed corpus on
chemotherapy-related cognitive impairment ("chemobrain"): 774 records published from 1994 to 2026, 733 of them
with an abstract.

**Report:** [arlindomatias.github.io/text-mining/chemobrain_pubmed/reports/report.html](https://arlindomatias.github.io/text-mining/chemobrain_pubmed/reports/report.html)

## Overview

The pipeline reads a PubMed export in MEDLINE format (title, abstract, authors, affiliations, journal, date, MeSH
terms and author keywords of each record) and produces bibliometric indicators and networks, word and bigram
frequencies, a topic model, counts of the genes, diseases and chemicals mentioned in the abstracts (PubTator3) and
a STRING interaction map of the cited genes/proteins.

## Repository structure

```
.
├── Snakefile                         # Snakemake workflow that runs the whole pipeline
├── config.yaml                       # Corpus settings (input, periods, numbers of terms/topics, STRING)
├── envs/
│   ├── text-mining.yaml              # Conda environment `text-mining` used by the analysis rules
│   ├── text-mining.linux-64.pin.txt  # Exact package versions (linux-64)
│   └── report.yaml                   # Conda environment `report` (HTML report)
├── data/
│   └── abstracts.txt                 # PubMed export in MEDLINE format (the corpus)
├── results/                          # Result tables (.csv)
├── plots/                            # Figures
├── reports/
│   ├── report.html                   # HTML report of the whole analysis (rule `report`)
│   └── sessionInfo.txt               # Package versions of the analysis environment
└── cache/                            # PubTator3 and STRING downloads (generated, not versioned)
```

The Python scripts are shared and live in [`../scripts/pubmed/`](../scripts/pubmed).

## Pipeline

| Rule | Script (`../scripts/pubmed/`) | Main outputs |
|---|---|---|
| `bibliometrics` | `bibliometrics.py` | `results/main_information.csv`, `results/top_*.csv`, `results/lotka_law.csv`, `results/thematic_map.csv`, network and theme plots |
| `word_frequency` | `word_frequency.py` | `results/word_frequency.csv`, `results/bigram_frequency.csv`, `results/word_frequency_by_period.csv` |
| `topics` | `topics.py` | `results/topics.csv`, `results/article_topics.csv`, `results/topic_share_by_period.csv` |
| `entities` | `entities.py` | `results/entity_types.csv`, `results/all_annotations.csv`, `results/gene_counts_by_*.csv`, `results/chemical_counts_by_id.csv`, `results/disease_counts_by_id.csv` |
| `string_network` | `string_network.py` | `results/string_nodes.csv`, `results/string_interactions.csv`, `results/string_enrichment.csv` |
| `string_analysis` | `string_analysis.py` | `plots/string_network_centrality.png`, `results/string_centrality.csv`, `results/string_robustness.csv`, `results/string_cluster_enrichment.csv`, `results/string_cocitation_*.csv`, `results/string_expansion_*.csv` |
| `session_info` | `session_info.py` | `reports/sessionInfo.txt` |
| `report` | `report.py` | `reports/report.html` |

`common.py` is imported by every step (config, paths, MEDLINE parser, plot style). Logs go to `logs/{rule}.log`.

```bash
snakemake -n --use-conda               # dry-run
snakemake --use-conda --cores 2
```

## Methods summary

- **Corpus:** MEDLINE records are parsed field by field (continuation lines joined). Publication periods
  compared over time are ≤2015, 2016–2020 and 2021–2026 (`periods` in `config.yaml`).
- **Bibliometrics:** counts per article of authors, journals, countries, MeSH terms (check tags such as Humans,
  Animals, sex, age groups, Mice, Rats and study designs left out) and author keywords. **Countries** come from
  the author affiliations (the last part of each address); 733 of the 774 articles have an identifiable country.
  **Lotka's law** is fitted by log–log regression. **Themes** are Louvain communities of the 150 most frequent
  MeSH terms, using association strength; centrality and density follow Callon's definitions, as in
  bibliometrix. The **conceptual structure** is a correspondence analysis of MeSH terms in at least 15 articles,
  with k-means clusters. MEDLINE records carry no citation counts, so there is no "most cited papers" table.
- **Words:** titles and abstracts are lower-cased and split into words; English stop words and generic abstract
  words are removed. Changes between periods are measured per 1,000 words.
- **Topics:** TF-IDF of unigrams and bigrams (in ≥ 5 articles and ≤ 50% of them) and NMF with 8 topics.
- **Entities:** pre-computed [PubTator3](https://www.ncbi.nlm.nih.gov/research/pubtator3/) annotations of each
  title and abstract, fetched by PMID (761 of the 774 articles have annotations). NCBI Gene IDs are
  species-specific (human *TNF* 7124, rat *Tnf* 24835, mouse *Tnf* 21926), so genes are also grouped by symbol.
- **Interaction map:** the genes cited in at least 3 articles (62 proteins) are mapped to human STRING proteins
  (rat and mouse genes become their human orthologs), and their interactions with combined score ≥ 0.7 are
  drawn (501 interactions). In both maps the names sit at the centre of the nodes: after the layout, the
  outlying nodes are brought closer to the rest and the nodes are then pushed apart until neither the
  circles nor the names overlap. A few PubTator3 normalisations are corrected first (`SYMBOL_FIXES` in
  `string_network.py`): COX-2 → *PTGS2* (not mitochondrial *MT-CO2*), Iba1 → *AIF1*, *DFNA34* → *NLRP3*, p53
  pseudogenes → *TP53*; generic "Wnt" mentions are left out. Enrichment is STRING's, against the whole human
  genome, so inflammation-heavy sets also hit infection pathways in KEGG.
- **Network analyses:** degree, betweenness and eigenvector centrality of each protein. The network is
  rebuilt at scores 0.4, 0.7 and 0.9 and without STRING's text-mining channel, which reads PubMed and is
  therefore not independent of this corpus; degree and clusters of each version are compared with the main
  one (Spearman and adjusted Rand). Each Louvain cluster is tested for enrichment on its own, against the
  genome and against the rest of the network. **Co-citation:** pairs of proteins cited in the same abstract
  are compared with STRING interactions, against a null model that shuffles which proteins each article
  cites, keeping articles per protein and proteins per article (2,000 permutations). **Expansion:** proteins
  outside the network with at least 8 direct links to it (experiments or curated databases), ranked by a
  hypergeometric p-value that accounts for how connected each is in STRING. Expansion is inferred from
  STRING alone: the corpus says nothing about those proteins, and every table and figure marks which values
  are inferred.
- **Reproducibility:** a fixed seed (`seed` in `config.yaml`), ties broken alphabetically, network layouts with a
  fixed seed and a fixed number of iterations, and package versions pinned in `envs/text-mining.linux-64.pin.txt`: every run gives
  the same tables and figures.

## Some results

| | |
|---|---|
| ![Annual production](plots/annual_production.png) | ![Thematic map](plots/thematic_map.png) |
| ![MeSH co-occurrence network](plots/keyword_cooccurrence_network.png) | ![Topic share by period](plots/topic_share_by_period.png) |

![Top biomedical entities](plots/top_entities.png)

![STRING protein interaction map](plots/string_network.png)

![Interaction map by degree and betweenness](plots/string_network_centrality.png)

![Centrality and robustness](plots/string_centrality.png)

![Enrichment of each cluster](plots/string_cluster_enrichment.png)

## Data

The corpus (`data/abstracts.txt`) comes from [PubMed](https://pubmed.ncbi.nlm.nih.gov/) (U.S. National Library of
Medicine). The copyright of each abstract belongs to its authors or publishers; the file is included for research
and teaching use only. A new corpus can be downloaded with `../scripts/pubmed/fetch_pubmed.py`.
