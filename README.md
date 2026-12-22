# Text mining: the chemotherapy-related cognitive impairment literature

Reproducible Snakemake + Python workflows for text mining and bibliometric analysis of PubMed corpora on
chemotherapy-related cognitive impairment ("chemobrain"). They go from a PubMed export to bibliometrics,
word frequencies, topic models, biomedical named entities and a protein–protein interaction (PPI) map of the
genes cited in the literature.

| Folder | Corpus | Input | What it does |
|---|---|---|---|
| [`chemobrain_pubmed/`](chemobrain_pubmed) | 774 PubMed records, 1994–2026 | PubMed export in MEDLINE format | Bibliometrics (bibliometrix-style), word/bigram frequencies, NMF topics, PubTator3 entities, STRING interaction map, enrichment and network analyses |

```
PubMed (MEDLINE export) ──► chemobrain_pubmed ─► bibliometrics, words, topics
                                               └► PubTator3 entities ─► STRING interaction map + enrichment
                                                                        └► centrality, clusters, co-citation
```

## Reports

Each project has an HTML report that walks through the analysis from the input data to the last step,
with figures and tables:

| Project | Report |
|---|---|
| `chemobrain_pubmed` | [Chemobrain literature: text mining of PubMed abstracts](https://arlindomatias.github.io/text-mining/chemobrain_pubmed/reports/report.html) |

The reports are built by the `report` rule of each Snakefile (`reports/report.html`) and published with
GitHub Pages.

## Project layout

Every project follows the same folder layout (other folders, such as `logs/` or `cache/`, are added when needed).
The scripts are not inside the projects: they live in the repository-level [`scripts/`](scripts) folder,
shared by the projects (see below).

| Folder | Contents |
|---|---|
| `data/` | Input corpus (PubMed export in MEDLINE format) |
| `results/` | Result tables only (`.csv`) |
| `plots/` | All figures |
| `envs/` | Conda environments; each `envs/<name>.yaml` creates the environment `<name>` and has a `<name>.linux-64.pin.txt` lock when pinned |
| `reports/` | `report.html`: self-contained HTML report explaining the results with figures, from the first to the last step |

Downloads from PubTator3 and STRING are cached in each project's `cache/` folder, which is not versioned.

### Shared scripts

```
scripts/
├── html_report.py            # HTML report builder used by every project's report rule
└── pubmed/                   # PubMed text-mining projects
    ├── common.py             # config, paths, MEDLINE parser, plot style (imported by every step)
    ├── bibliometrics.py      # production, authors, journals, countries, MeSH, Lotka, networks, themes
    ├── word_frequency.py     # word and bigram frequencies, overall and by period
    ├── topics.py             # TF-IDF + NMF topic model
    ├── entities.py           # PubTator3 annotations (genes, diseases, chemicals, species...)
    ├── string_network.py     # STRING interaction map and functional enrichment of the cited genes
    ├── session_info.py       # package versions for the report appendix
    ├── report.py             # HTML report of a project
    └── fetch_pubmed.py       # downloads a PubMed search in MEDLINE format (NCBI E-utilities)
```

Everything specific to a corpus (input file, periods, numbers of terms and topics, STRING settings, seed) is in
the project's `config.yaml`. To analyse another corpus, create a folder with the same layout, put its MEDLINE
file in `data/`, and copy and edit `config.yaml` and the `Snakefile`.

## How to run

Snakemake 9 and conda are needed. From a project folder:

```bash
cd chemobrain_pubmed
snakemake -n --use-conda               # dry-run
snakemake --use-conda --cores 2
```

The `entities` and `string_network` rules need internet access the first time. The workflow takes a few
minutes, plus the time to build the conda environments on the first run; the results are the same on every run.

The scripts can also be run without Snakemake, from a project folder, with any Python 3 that has the packages
of `envs/text-mining.yaml` (missing packages are installed with pip the first time):

```bash
cd chemobrain_pubmed
python ../scripts/pubmed/bibliometrics.py
```

To build a new corpus from a PubMed search:

```bash
python ../scripts/pubmed/fetch_pubmed.py "chemobrain OR chemotherapy-related cognitive impairment" -o data/new_corpus.txt
```

NCBI asks for a contact e-mail: set it in the `NCBI_EMAIL` environment variable (optional).

## Data

The abstracts and metadata come from [PubMed](https://pubmed.ncbi.nlm.nih.gov/) (U.S. National Library of
Medicine); entity annotations come from [PubTator3](https://www.ncbi.nlm.nih.gov/research/pubtator3/) (NCBI)
and interactions from [STRING](https://string-db.org/). The copyright of each abstract belongs to its authors
or publishers; the corpus is included for research and teaching use only.

This repository replaces the R and Python scripts of
[projects/text_analysis](https://github.com/arlindomatias/projects/tree/a43df18a2f39ada3d7491be59d7fc9f1ca430b38/text_analysis)
(bibliometrix, BERN2 annotation, NCBI E-utilities).
