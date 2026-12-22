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
cen, rob = read("string_centrality.csv"), read("string_robustness.csv")
net_summary = dict(zip(*read("string_network_summary.csv").to_dict("list").values()))
cluster_enr = read("string_cluster_enrichment.csv")
coc, coc_test = read("string_cocitation_pairs.csv"), read("string_cocitation_test.csv")
cand = read("string_expansion_candidates.csv")
bcfg, tcfg, scfg = cfg["bibliometrics"], cfg["topics"], cfg["string"]

r = Report(prm.title, subtitle=prm.subtitle)

# ---------------------------------------------------------------- summary
r.h2("Summary")
r.md(f"""
* The corpus has **{val["Documents"]}** articles, {val["Timespan"].replace("–", " to ")}. {int(annual.iloc[-2]['Year'])} has {int(annual.iloc[-2]['Articles'])} of them.
* The most cited genes/proteins are {', '.join(f'*{g}*' for g in genes['symbol'].head(3))}.
* {len(nodes)} cited proteins map to STRING, with **{len(edges):,}** interactions.
""")

# ---------------------------------------------------------------- data
r.h2("Data")
r.md(prm.design)
r.kpis([(val["Documents"], "articles"), (val["Documents with abstract"], "with abstract"),
        (val["Timespan"].replace("–", " to "), "years"), (val["Sources (journals)"], "journals"), (val["Authors"], "authors")])
r.table(info, "Main information about the corpus.")
r.md(prm.pipeline)

# ---------------------------------------------------------------- bibliometrics
r.h2("Bibliometrics")
r.h3("Annual production")
last, prev = annual.iloc[-1], annual.iloc[-2]
r.md(f"""
Publications grew from a handful per year before 2010 to **{int(prev['Articles'])}** in {int(prev['Year'])}.
{int(last['Year'])} is a partial year, with {int(last['Articles'])} articles in the export.
""")
r.figure(f"{P}/annual_production.png", "Articles per publication year.")

r.h3("Authors, journals and countries")
r.figure(f"{P}/top_authors.png", "Most productive authors, by number of articles.")
r.figure(f"{P}/top_journals.png", "Journals with most articles.")
r.md("""
Countries come from the last part of each author address. Each country counts once per article.
*First-author articles* uses only the first affiliation.
""")
r.figure(f"{P}/top_countries.png", "Articles with at least one affiliation in the country.")
r.table(countries.head(15), "Top countries.")

r.h3("MeSH terms and author keywords")
r.md("MeSH check tags are left out: Humans, Animals, Mice, Rats, sex, age groups and study designs.")
r.figure(f"{P}/top_mesh_terms.png", "Most frequent MeSH terms, by number of articles.")
r.figure(f"{P}/top_author_keywords.png", "Most frequent author keywords, by number of articles.")

r.h3("Lotka's law")
beta = None
try:
    import numpy as np
    b, _ = np.polyfit(np.log(lotka["Articles"]), np.log(lotka["Observed frequency"]), 1)
    beta = -b
except Exception:
    pass
r.md(f"""
**{lotka['Authors'].iloc[0]:,}** of {lotka['Authors'].sum():,} authors have a single article, or {lotka['Observed frequency'].iloc[0]:.0%}.
The fitted exponent is **β = {beta:.2f}**. Productivity is more concentrated than the classic law predicts.

Lotka's law says the share of authors with *n* articles falls as 1/*n*^β. The classic β is about 2.
""" if beta else "")
r.figure(f"{P}/lotka_law.png", "Observed and fitted author productivity, on log-log axes.")
r.table(lotka, "Author productivity.", collapsed=True)

r.h3("Collaboration network")
r.figure(f"{P}/collaboration_network.png",
         f"Co-authorship among the {bcfg['network_authors']} most productive authors. Colours are Louvain "
         "communities. Node size is the number of articles.")

r.h3("Themes")
r.md(f"""
Themes are Louvain communities of the {bcfg['theme_terms']} most frequent MeSH terms.
Links use the association strength between terms. The thematic map has two axes:

* *Centrality*: how strongly a theme links to the others.
* *Density*: how strongly the terms of a theme link to each other.

Both follow Callon's definitions, as in bibliometrix.
""")
r.figure(f"{P}/keyword_cooccurrence_network.png",
         f"Co-occurrence network of the {bcfg['network_terms']} most frequent MeSH terms, coloured by theme.")
r.figure(f"{P}/thematic_map.png", "Thematic map. Bubble size is the number of term occurrences.")
r.table(themes[["cluster", "label", "n_terms", "frequency", "centrality", "density", "terms"]],
        "Themes and their terms.")
r.figure(f"{P}/thematic_evolution.png", "Share of articles with each of the most frequent MeSH terms, by period.")
r.figure(f"{P}/conceptual_structure.png",
         f"Correspondence analysis of MeSH terms in ≥ {bcfg['ca_min_articles']} articles, with k-means clusters.")

# ---------------------------------------------------------------- words
r.h2("Words")
r.md(f"""
* Most frequent words: {', '.join(f'*{w}*' for w in words['word'].head(8))}.
* Most frequent bigrams: {', '.join(f'*{w}*' for w in bigrams['bigram'].head(6))}.

Titles and abstracts are lower-cased and split into words. English stop words are removed.
Generic abstract words such as *study*, *results* and *methods* are removed too.
""")
r.figure(f"{P}/top_words.png", "Most frequent words.")
r.figure(f"{P}/top_bigrams.png", "Most frequent bigrams.")
r.figure(f"{P}/word_change_by_period.png",
         "Words whose frequency changed most between the first and last period. Unit: per 1,000 words.")

# ---------------------------------------------------------------- topics
r.h2("Topics")
r.md(f"""
The model extracted {tcfg['n_topics']} topics with non-negative matrix factorization, NMF.

* Input: the TF-IDF matrix of titles and abstracts.
* Terms: unigrams and bigrams in at least {tcfg['min_df']} articles.
* Each article is assigned to its dominant topic.
* Topic share of an article: its NMF weight divided by the sum of its weights.
""")
r.figure(f"{P}/topics_top_words.png", "Top words of each topic.")
r.table(topics[["topic", "top_words", "articles", "share_%", "example_title"]],
        "Topics, number of articles where each is dominant and mean share.")
r.figure(f"{P}/topic_share_by_period.png", "Mean topic share by publication period.")

# ---------------------------------------------------------------- entities
r.h2("Biomedical entities (PubTator3)")
n_ann = int(types["n_mentions"].sum())
r.md(f"""
* PubTator3 has **{n_ann:,}** mentions in this corpus.
* Most cited genes/proteins: {', '.join(f'*{g}*' for g in genes['symbol'].head(8))}.
* Most cited chemicals: {', '.join(chem['name'].dropna().head(5))}.

Annotations are pre-computed by [PubTator3](https://www.ncbi.nlm.nih.gov/research/pubtator3/) and fetched by PMID.
They cover genes, diseases, chemicals, species, cell lines and variants.

NCBI Gene IDs are species-specific. *TNF* is 7124 in human, 24835 in rat and 21926 in mouse.
Genes are therefore also grouped by symbol across species.
""")
r.table(types, "Annotations by entity type.")
r.figure(f"{P}/top_entities.png", "Most frequent genes, chemicals and diseases, by number of articles.")
r.figure(f"{P}/top_genes.png", "Most frequent genes/proteins, orthologs grouped.")

# ---------------------------------------------------------------- STRING
r.h2("Protein interaction map (STRING)")
hubs = nodes.sort_values("degree", ascending=False)["string_name"].head(8)
isolated = nodes.loc[nodes["degree"] == 0, "string_name"].tolist()
r.md(f"""
* **{len(nodes)}** genes/proteins cited in at least {scfg['min_articles']} articles map to human STRING proteins.
* They have **{len(edges):,}** interactions with combined score ≥ {scfg['score'] / 1000:.1f}.
* The most connected proteins are {', '.join(hubs)}.
{('* Without interactions: ' + ', '.join(isolated) + '.') if isolated else ''}

A few PubTator3 normalisations are corrected first:

* COX-2 → *PTGS2*
* Iba1 → *AIF1*
* *DFNA34* → *NLRP3*
* p53 pseudogenes → *TP53*

Generic Wnt mentions are left out.
""")
r.figure(f"{P}/string_network.png", "Interaction map. Node size = articles, colour = Louvain cluster.")
r.figure(f"{P}/string_network_string_db.png", "The same network drawn by the STRING server.", width="80%")
r.table(nodes[["string_name", "n_articles", "degree", "cluster", "corpus_symbols", "annotation"]],
        "Proteins of the network.", max_rows=30, collapsed=True)
r.h3("Functional enrichment")
r.md("""
STRING tests the protein set against the whole human genome.
Sets rich in inflammatory cytokines also hit infection pathways in KEGG.
""")
r.figure(f"{P}/string_enrichment.png", "Top GO biological processes and KEGG pathways, by FDR.")
top = (enr[enr["category"].isin(["Process", "KEGG", "RCTM"])].sort_values("fdr")
       .groupby("category", sort=False).head(5))
r.table(top[["category", "term", "description", "genes_in_set", "fdr"]], "Top 5 terms per category.")

r.h3("Centrality and robustness")
rob_ref = rob[(rob["channels"] == "all") & (rob["min_score"] == scfg["score"] / 1000)].iloc[0]
rob_free = rob[(rob["channels"] == "no text mining") & (rob["min_score"] == scfg["score"] / 1000)].iloc[0]
r.md(f"""
* Degree and citations agree only in part: Spearman **{net_summary["degree_vs_articles_spearman"]:.2f}**
  (p = {net_summary["degree_vs_articles_p"]:.1g}). Connections are not a count of citations.
* The widest bridges between parts of the network are {", ".join(cen.nlargest(5, "betweenness")["string_name"])}.
* STRING mines PubMed too, so the text-mining channel is not independent of this corpus.
  Without it, {int(rob_free["interactions"]):,} of the {int(rob_ref["interactions"]):,} interactions remain
  and {int(rob_free["isolated"])} proteins have none.
* Degree survives that cut (Spearman **{rob_free["degree_spearman"]:.2f}**); the clusters do not
  (adjusted Rand **{rob_free["cluster_ari"]:.2f}**).
* With 100 Louvain seeds on the main network, the clusters have a median adjusted Rand of
  **{net_summary["cluster_ari_100_seeds_median"]:.2f}** against the published ones (lowest
  {net_summary["cluster_ari_100_seeds_min"]:.2f}).

Betweenness is the share of shortest paths through a protein. Eigenvector centrality weighs a protein by
how connected its partners are. The adjusted Rand index compares two partitions: 1 is the same partition,
0 is chance.
""")
r.figure(f"{P}/string_network_centrality.png",
         "The same network as above, by degree (node size) and betweenness (node colour). Edge width is "
         f"the STRING combined score (≥ {scfg['score'] / 1000:.1f}).")
r.figure(f"{P}/string_centrality.png",
         "Left: citations and connections. Middle: proteins that bridge the network. Right: agreement "
         f"with the main network (all channels, score ≥ {scfg['score'] / 1000:.1f}) at other cut-offs and "
         "without the text-mining channel.")
r.table(cen.head(20), "Centrality of the 20 most connected proteins.", collapsed=True)
r.table(rob, "Robustness of the network to the score cut-off and to the text-mining channel.")

r.h3("What each cluster does")
r.md("""
Each Louvain cluster is tested on its own, against the whole human genome and against the other proteins of
the network. The second test asks what separates a cluster from the rest of the set, not from the genome.
*Signal* is STRING's own score: it joins the observed/expected ratio with the significance.
""")
r.figure(f"{P}/string_cluster_enrichment.png",
         "Up to 7 terms per cluster, by signal, dropping terms that repeat the proteins of a term already "
         "shown. * marks terms still enriched against the other proteins of the network.")
top_c = (cluster_enr[cluster_enr["fdr_vs_network"] < 0.05].sort_values("signal", ascending=False)
         .groupby("cluster", sort=True).head(3).sort_values(["cluster", "signal"], ascending=[True, False]))
r.table(top_c[["cluster", "category", "description", "genes_in_set", "fdr_vs_genome", "fdr_vs_network", "proteins"]],
        "Top 3 terms per cluster against the rest of the network.")

r.h3("Co-citation and interaction")
t_all = coc_test[coc_test["string_channels"] == "all channels"].iloc[0]
t_free = coc_test[coc_test["string_channels"] == "no text mining"].iloc[0]
never = coc[(coc["group"] == "STRING only")].head(10)
r.md(f"""
* Of the {int(t_all["pairs"]):,} protein pairs, {int(t_all["cocited_pairs"])} appear in the same abstract and
  {int(t_all["string_pairs"])} interact in STRING. Both: **{int(t_all["both"])}**, against
  {t_all["both_expected"]:.0f} expected by chance (p = {t_all["p_permutation"]:.3g}).
* Co-cited pairs interact more often: {t_all["string_share_if_cocited"]:.0%} against
  {t_all["string_share_if_not_cocited"]:.0%} of the pairs never co-cited.
* Dropping the text-mining channel keeps the excess: {int(t_free["both"])} pairs against
  {t_free["both_expected"]:.0f} expected (p = {t_free["p_permutation"]:.3g}).
* **{int((coc["group"] == "STRING only").sum())}** pairs interact without text mining and were never cited in
  the same abstract. The first ones are {", ".join(never["protein_A"] + "-" + never["protein_B"])}.

The null model shuffles which proteins each article cites, keeping the articles per protein and the proteins
per article ({scfg["permutations"]:,} permutations). Pairs of proteins that are cited often therefore keep
their advantage.
""")
r.figure(f"{P}/string_cocitation.png",
         "Left: share of pairs that interact, by number of articles citing both. Right: interactions "
         "without text-mining evidence that no abstract of the corpus cites together.")
r.table(coc[coc["group"] == "STRING only"].head(20)[
    ["protein_A", "protein_B", "cocited_articles", "expected_cocited_articles", "string_score",
     "string_score_no_text_mining"]],
    "Interactions never co-cited in the corpus, by co-citations expected by chance.", collapsed=True)

r.h3("Candidate proteins outside the network")
inferred = cand[cand["articles_in_corpus"] == 0]
r.md(f"""
**Everything in this section is inferred.** The corpus does not cite these proteins, or cites them below the
cut-off of {scfg["min_articles"]} articles. They come from STRING alone.

* {len(cand)} proteins outside the network have at least {scfg["expand_min_links"]} direct links to it.
  {len(inferred)} of them are never cited in the corpus.
* The first ones are {", ".join(cand["protein"].head(8))}.
* A direct link is experimental or curated evidence. An inferred link is text mining, co-expression or
  genomic context. Only direct links are counted for the ranking.
* The cluster of a candidate is inferred by majority vote of the network proteins it links to.

*Fold over chance* compares the links of a candidate to the network with the links expected from how
connected it is in the whole STRING proteome ({scfg["proteome"]:,} human proteins). The p-value is
hypergeometric and is not corrected for the number of candidates tested. A candidate is a hypothesis for a search of the literature, not evidence about chemobrain.
""")
r.figure(f"{P}/string_expansion.png", f"The {scfg['expand_top']} highest-ranked candidate proteins.")
r.table(cand.head(20)[["rank", "protein", "articles_in_corpus", "direct_links", "inferred_links",
                       "fold_over_chance", "ranking_p", "inferred_cluster", "relevance_to_chemobrain"]],
        "Candidate proteins. Every column but the citations comes from STRING, not from the corpus.")

# ---------------------------------------------------------------- limitations
r.h2("Limitations")
r.md(f"""
* Counts show how often a term is mentioned. They do not show evidence for a mechanism.
* {int(last['Year'])} is a partial year. Do not compare it with full years.
* Entities depend on automatic PubTator3 annotations. Only a few were corrected by hand.
* The STRING background is the whole genome. The input genes were chosen by citation count.
* STRING's text-mining channel reads PubMed, so it is not independent of this corpus.
* Louvain clusters move with the seed and with the score cut-off. Read them as groups, not as borders.
* Candidate proteins outside the network are inferred from STRING. The corpus says nothing about them.
""")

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
        ("results/string_nodes.csv, string_interactions.csv", "STRING network, ready for Cytoscape"),
        ("results/string_enrichment.csv", "STRING functional enrichment"),
        ("results/string_centrality.csv, string_robustness.csv, string_network_summary.csv",
         "Centrality and robustness of the network"),
        ("results/string_cluster_enrichment.csv", "Enrichment of each cluster"),
        ("results/string_cocitation_pairs.csv, string_cocitation_test.csv", "Co-citation against STRING"),
        ("results/string_expansion_candidates.csv, string_expansion_links.csv",
         "Candidate proteins outside the network (inferred)"),
    ],
    env_files=sorted(inp.envs),
    config_files=list(inp.config),
    session_file=inp.session,
)
r.write(out.html)
