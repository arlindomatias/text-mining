"""HTML report of a PubMed text-mining project: corpus → bibliometrics → words → topics → entities → STRING.

Run through Snakemake (`script:` directive, rule `report`). It only reads results/ and plots/;
project-specific text comes from `snakemake.params`.
"""
import os
import sys

import pandas as pd

# Shared report module: <repository>/scripts/html_report.py (this script lives in scripts/pubmed/).
sys.path.insert(0, os.path.join(snakemake.scriptdir, ".."))  # noqa: F821
from html_report import Report  # noqa: E402

inp, out, prm, cfg = snakemake.input, snakemake.output, snakemake.params, snakemake.config  # noqa: F821
P, R = "plots", "results"


def read(name):
    return pd.read_csv(f"{R}/{name}")


info = read("main_information.csv")
val = dict(zip(info["Description"], info["Result"]))
annual = read("annual_production.csv")
authors, journals, countries = read("top_authors.csv"), read("top_journals.csv"), read("top_countries.csv")
mesh, keywords = read("top_mesh_terms.csv"), read("top_author_keywords.csv")
lotka = read("lotka_law.csv")
themes = read("thematic_map.csv")
words, bigrams = read("word_frequency.csv"), read("bigram_frequency.csv")
topics, topic_period = read("topics.csv"), read("topic_share_by_period.csv")
types = read("entity_types.csv")
genes = read("gene_counts_by_symbol.csv")
chem, dis = read("chemical_counts_by_id.csv"), read("disease_counts_by_id.csv")
nodes, edges, enr = read("string_nodes.csv"), read("string_interactions.csv"), read("string_enrichment.csv")
bcfg, tcfg, scfg = cfg["bibliometrics"], cfg["topics"], cfg["string"]

r = Report(prm.title, subtitle=prm.subtitle)

# ---------------------------------------------------------------- data
r.h2("Data")
r.md(prm.design)
r.kpis([(val["Documents"], "articles"), (val["Documents with abstract"], "with abstract"),
        (val["Timespan"], "years"), (val["Sources (journals)"], "journals"), (val["Authors"], "authors")])
r.table(info, "Main information about the corpus.")
r.md(prm.pipeline)

# ---------------------------------------------------------------- bibliometrics
r.h2("Bibliometrics")
r.h3("Annual production")
last, prev = annual.iloc[-1], annual.iloc[-2]
r.md(f"""
Publications grew from a handful per year before 2010 to **{int(prev['Articles'])}** in {int(prev['Year'])}.
{int(last['Year'])} is a partial year ({int(last['Articles'])} articles in the export).
""")
r.figure(f"{P}/annual_production.png", "Articles per publication year.")

r.h3("Authors, journals and countries")
r.figure(f"{P}/top_authors.png", "Most productive authors (articles).")
r.figure(f"{P}/top_journals.png", "Journals with most articles.")
r.md("""
Countries come from the author affiliations (the last part of each address) and are counted once per
article; *First-author articles* uses only the first affiliation.
""")
r.figure(f"{P}/top_countries.png", "Articles with at least one affiliation in the country.")
r.table(countries.head(15), "Top countries.")

r.h3("MeSH terms and author keywords")
r.md("MeSH check tags (Humans, Animals, sex, age groups, Mice, Rats, study designs) are left out.")
r.figure(f"{P}/top_mesh_terms.png", "Most frequent MeSH terms (articles).")
r.figure(f"{P}/top_author_keywords.png", "Most frequent author keywords (articles).")

r.h3("Lotka's law")
beta = None
try:
    import numpy as np
    b, _ = np.polyfit(np.log(lotka["Articles"]), np.log(lotka["Observed frequency"]), 1)
    beta = -b
except Exception:
    pass
r.md(f"""
Lotka's law predicts that the share of authors with *n* articles falls as 1/*n*^β with β ≈ 2.
Here **{lotka['Authors'].iloc[0]:,}** of {lotka['Authors'].sum():,} authors ({lotka['Observed frequency'].iloc[0]:.0%})
have a single article, and the fitted exponent is **β = {beta:.2f}**: productivity is even more concentrated
than the classic law predicts.
""" if beta else "")
r.figure(f"{P}/lotka_law.png", "Observed and fitted author productivity (log–log).")
r.table(lotka, "Author productivity.", collapsed=True)

r.h3("Collaboration network")
r.figure(f"{P}/collaboration_network.png",
         f"Co-authorship among the {bcfg['network_authors']} most productive authors; colours are Louvain "
         "communities, node size is the number of articles.")

r.h3("Themes")
r.md(f"""
Themes are Louvain communities of the {bcfg['theme_terms']} most frequent MeSH terms, using the association
strength between terms. In the thematic map, *centrality* measures how strongly a theme links to the others
and *density* how strongly its terms link to each other (Callon's definitions, as in bibliometrix).
""")
r.figure(f"{P}/keyword_cooccurrence_network.png",
         f"Co-occurrence network of the {bcfg['network_terms']} most frequent MeSH terms, coloured by theme.")
r.figure(f"{P}/thematic_map.png", "Thematic map; bubble size is the number of term occurrences.")
r.table(themes[["cluster", "label", "n_terms", "frequency", "centrality", "density", "terms"]],
        "Themes and their terms.")
r.figure(f"{P}/thematic_evolution.png", "Share of articles with each of the most frequent MeSH terms, by period.")
r.figure(f"{P}/conceptual_structure.png",
         f"Correspondence analysis of MeSH terms in ≥ {bcfg['ca_min_articles']} articles, with k-means clusters.")

# ---------------------------------------------------------------- words
r.h2("Words")
r.md(f"""
Titles and abstracts are lower-cased and split into words; English stop words and generic abstract words
(*study*, *results*, *methods*…) are removed. The most frequent words are
{', '.join(f'*{w}*' for w in words['word'].head(8))}; the most frequent bigrams are
{', '.join(f'*{w}*' for w in bigrams['bigram'].head(6))}.
""")
r.figure(f"{P}/top_words.png", "Most frequent words.")
r.figure(f"{P}/top_bigrams.png", "Most frequent bigrams.")
r.figure(f"{P}/word_change_by_period.png",
         "Words whose frequency (per 1,000 words) changed most between the first and the last period.")

# ---------------------------------------------------------------- topics
r.h2("Topics")
r.md(f"""
{tcfg['n_topics']} topics were extracted with non-negative matrix factorization (NMF) of the TF-IDF matrix of
titles + abstracts (unigrams and bigrams in at least {tcfg['min_df']} articles). Each article is assigned to its
dominant topic; the topic share of an article is its NMF weight divided by the sum of its weights.
""")
r.figure(f"{P}/topics_top_words.png", "Top words of each topic.")
r.table(topics[["topic", "top_words", "articles", "share_%", "example_title"]],
        "Topics, number of articles where each is dominant and mean share.")
r.figure(f"{P}/topic_share_by_period.png", "Mean topic share by publication period.")

# ---------------------------------------------------------------- entities
r.h2("Biomedical entities (PubTator3)")
n_ann = int(types["n_mentions"].sum())
r.md(f"""
Pre-computed [PubTator3](https://www.ncbi.nlm.nih.gov/research/pubtator3/) annotations of each title and
abstract were fetched by PMID: **{n_ann:,}** mentions of genes, diseases, chemicals, species, cell lines and
variants. NCBI Gene IDs are species-specific (human *TNF* 7124, rat *Tnf* 24835, mouse *Tnf* 21926), so genes are
also grouped by symbol across species. The most cited genes/proteins are
{', '.join(f'*{g}*' for g in genes['symbol'].head(8))}; the most cited chemicals are
{', '.join(chem['name'].dropna().head(5))}.
""")
r.table(types, "Annotations by entity type.")
r.figure(f"{P}/top_entities.png", "Most frequent genes, chemicals and diseases (articles).")
r.figure(f"{P}/top_genes.png", "Most frequent genes/proteins, orthologs grouped.")

# ---------------------------------------------------------------- STRING
r.h2("Protein interaction map (STRING)")
hubs = nodes.sort_values("degree", ascending=False)["string_name"].head(8)
isolated = nodes.loc[nodes["degree"] == 0, "string_name"].tolist()
r.md(f"""
The genes/proteins cited in at least {scfg['min_articles']} articles were mapped to human STRING proteins
(**{len(nodes)}** proteins) and their interactions with combined score ≥ {scfg['score'] / 1000:.1f} were
downloaded: **{len(edges):,}** interactions. The most connected proteins are {', '.join(hubs)}.
{('Without interactions: ' + ', '.join(isolated) + '.') if isolated else ''}
A few PubTator3 normalisations are corrected first: COX-2 → *PTGS2*, Iba1 → *AIF1*, *DFNA34* → *NLRP3*,
p53 pseudogenes → *TP53*; generic "Wnt" mentions are left out.
""")
r.figure(f"{P}/string_network.png", "Interaction map: node size = articles, colour = Louvain cluster.")
r.figure(f"{P}/string_network_string_db.png", "The same network drawn by the STRING server.", width="80%")
r.table(nodes[["string_name", "n_articles", "degree", "cluster", "corpus_symbols", "annotation"]],
        "Proteins of the network.", max_rows=30, collapsed=True)
r.h3("Functional enrichment")
r.md("""
STRING enrichment of the protein set against the whole human genome. Sets rich in inflammatory cytokines also
hit infection pathways in KEGG.
""")
r.figure(f"{P}/string_enrichment.png", "Top GO biological processes and KEGG pathways (FDR).")
top = (enr[enr["category"].isin(["Process", "KEGG", "RCTM"])].sort_values("fdr")
       .groupby("category", sort=False).head(5))
r.table(top[["category", "term", "description", "genes_in_set", "fdr"]], "Top 5 terms per category.")

# ---------------------------------------------------------------- appendix
r.appendix(
    outputs=[
        ("results/main_information.csv", "Corpus summary"),
        ("results/top_*.csv", "Authors, journals, countries, MeSH terms and author keywords"),
        ("results/thematic_map.csv, thematic_evolution.csv, conceptual_structure.csv", "Themes"),
        ("results/word_frequency.csv, bigram_frequency.csv", "Word and bigram counts"),
        ("results/topics.csv, article_topics.csv", "Topics and the topic of each article"),
        ("results/all_annotations.csv", "Every PubTator3 annotation"),
        ("results/gene_counts_by_*.csv, chemical_counts_by_id.csv, disease_counts_by_id.csv", "Entity counts"),
        ("results/string_nodes.csv, string_interactions.csv", "STRING network (Cytoscape-ready)"),
        ("results/string_enrichment.csv", "STRING functional enrichment"),
    ],
    env_files=sorted(inp.envs),
    config_files=list(inp.config),
    session_file=inp.session,
)
r.write(out.html)
