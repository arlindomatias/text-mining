# text-mining

Text mining and bibliometric analysis of a PubMed corpus on **chemotherapy-related cognitive
impairment ("chemobrain")**, written in Python.

The corpus, [`data/abstracts.txt`](data/abstracts.txt), is a PubMed export in MEDLINE format
(the file PubMed's *Save → Format: PubMed* produces): 774 records published from 1994 to 2026,
733 of them with an abstract. Each record has its title, abstract, authors, affiliations,
journal, publication date, MeSH terms and author keywords.

This project is the Python counterpart of the R and Python scripts in
[projects/text_analysis](https://github.com/arlindomatias/projects/tree/a43df18a2f39ada3d7491be59d7fc9f1ca430b38/text_analysis)
(bibliometrix, BERN2 annotation, NCBI E-utilities), adapted to a PubMed corpus.

## What it does

| Script | Analysis | Main outputs |
|---|---|---|
| [`scripts/bibliometrics.py`](scripts/bibliometrics.py) | Main information, annual production, most productive authors, journals and countries, top MeSH terms and author keywords, Lotka's law, author collaboration network, MeSH co-occurrence network, thematic map, thematic evolution, conceptual structure (correspondence analysis) | `main_information.csv`, `top_*.csv`, `lotka_law.png`, `collaboration_network.png`, `keyword_cooccurrence_network.png`, `thematic_map.png`, `thematic_evolution.png`, `conceptual_structure.png` |
| [`scripts/word_frequency.py`](scripts/word_frequency.py) | Word and bigram frequencies in titles and abstracts (stop words removed), overall and by period; words that gained or lost ground | `word_frequency.csv`, `bigram_frequency.csv`, `top_words.png`, `word_change_by_period.png` |
| [`scripts/topics.py`](scripts/topics.py) | Topic modelling (TF-IDF + NMF, 8 topics), topic of each article, topic share by period | `topics.csv`, `article_topics.csv`, `topics_top_words.png`, `topic_share_by_period.png` |
| [`scripts/entities.py`](scripts/entities.py) | Biomedical named entities (genes/proteins, diseases, chemicals, species, cell lines, variants) from [PubTator3](https://www.ncbi.nlm.nih.gov/research/pubtator3/), counted by mention, by NCBI Gene/MeSH ID and by gene symbol across species | `entity_types.csv`, `gene_counts_by_*.csv`, `chemical_counts_by_id.csv`, `disease_counts_by_id.csv`, `top_entities.png`, `top_genes.png` |
| [`scripts/string_network.py`](scripts/string_network.py) | Protein–protein interaction map of the genes/proteins cited in at least 3 articles, from [STRING](https://string-db.org/) (human, high confidence ≥ 0.7), with clusters, hubs and functional enrichment (GO, KEGG, Reactome...) | `string_nodes.csv`, `string_interactions.csv`, `string_enrichment.csv`, `string_network.png`, `string_network_string_db.png`, `string_enrichment.png` |
| [`scripts/fetch_pubmed.py`](scripts/fetch_pubmed.py) | Downloads any PubMed search in MEDLINE format with the NCBI E-utilities, to build a new corpus | a MEDLINE `.txt` file |

Tables are saved to [`results/tables`](results/tables) and figures to
[`results/figures`](results/figures). Periods compared over time: ≤2015, 2016–2020 and
2021–2026.

Notes on the methods:

- **Countries** come from the author affiliations (the last part of each address); a country
  is counted once per article. 733 of the 774 articles have an identifiable country.
- **Themes** (thematic map and network colours) are Louvain communities of the 150 most frequent
  MeSH terms, using association strength between terms; centrality and density follow Callon's
  definitions, as in bibliometrix. MeSH check tags (Humans, Animals, Male, Female, age groups,
  Mice, Rats, study designs) are left out.
- **Entities** are pre-computed PubTator3 annotations of each title and abstract, fetched by PMID
  (the BERN2 server used in the original R script is no longer online). The first run downloads
  them to `cache/pubtator/` (about 20 s); later runs use the cache. NCBI Gene IDs are
  species-specific (human *TNF* 7124, rat *Tnf* 24835, mouse *Tnf* 21926), so
  `gene_counts_by_symbol.csv` also groups orthologs by symbol.
- **Interaction map:** the genes found by PubTator3 in at least 3 articles (62 proteins) are
  mapped to their human STRING proteins (rat and mouse genes become their human orthologs), and
  STRING's high-confidence interactions (combined score ≥ 0.7) among them are drawn. Node size is
  the number of articles citing the protein; colours are Louvain clusters on the STRING scores.
  A few PubTator3 normalisations are corrected first (`SYMBOL_FIXES` in the script): COX-2 →
  *PTGS2* (not mitochondrial *MT-CO2*), Iba1 → *AIF1*, *DFNA34* → *NLRP3*, p53 pseudogenes →
  *TP53*; generic "Wnt" mentions are left out. Enrichment is STRING's, against the whole human
  genome, so inflammation-heavy sets also hit infection pathways in KEGG. STRING answers are
  cached in `cache/string/`.
- MEDLINE records carry no citation counts, so there is no "most cited papers" table.

## Some results

| | |
|---|---|
| ![Annual production](results/figures/annual_production.png) | ![Thematic map](results/figures/thematic_map.png) |
| ![MeSH co-occurrence network](results/figures/keyword_cooccurrence_network.png) | ![Topic share by period](results/figures/topic_share_by_period.png) |

![Top biomedical entities](results/figures/top_entities.png)

![STRING protein interaction map](results/figures/string_network.png)

## How to use

You need Python 3 (tested with Python 3.15 on Windows). Any missing packages (pandas, numpy,
matplotlib, scikit-learn, networkx, pycountry, adjustText) are installed automatically the first
time you run a script. The entity and STRING steps need an internet connection the first time.

On Windows, double-click `run_all.bat`. Or, in a terminal, from the project folder:

```
py run_all.py
```

Each analysis can also be run on its own, for example `py scripts/topics.py`. The whole
pipeline takes one to two minutes, and the results are the same on every run.

To analyse another corpus, download it with `fetch_pubmed.py` (or export it from the PubMed
website in *PubMed* format) and save it as `data/abstracts.txt`:

```
py scripts/fetch_pubmed.py "chemobrain OR chemotherapy-related cognitive impairment" -o data/new_corpus.txt
```

NCBI asks for a contact e-mail: set it in the `NCBI_EMAIL` environment variable (optional).

## Data

The abstracts and metadata in `data/abstracts.txt` come from
[PubMed](https://pubmed.ncbi.nlm.nih.gov/) (U.S. National Library of Medicine); entity
annotations come from PubTator3 (NCBI). The copyright of each abstract belongs to its
authors or publishers; the file is included for research and teaching use only.
