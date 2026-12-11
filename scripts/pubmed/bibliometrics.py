#!/usr/bin/env python3
"""Bibliometric analysis of the PubMed corpus.

Python counterpart of a bibliometrix workflow, built from the MEDLINE fields:
main information, annual production, most productive authors, journals,
countries and keywords, Lotka's law, co-authorship and keyword co-occurrence
networks, a thematic map, thematic evolution and the conceptual structure
(correspondence analysis of MeSH terms).
"""
import sys

if 'snakemake' in globals():  # run by Snakemake (script: directive): find the shared modules
    sys.path.insert(0, snakemake.scriptdir)  # noqa: F821

import itertools
import re
from collections import Counter

from common import (CONFIG, FIGURES, SEED, most_common, MESH_CHECK_TAGS, PERIODS, SERIES, BLUE, TEXT, TEXT_2,
                    barh, clean_mesh, ensure_package, load_corpus, norm_keyword,
                    np, pd, plt, save_table)

nx = ensure_package('networkx')
pycountry = ensure_package('pycountry')
KMeans = ensure_package('sklearn.cluster', 'scikit-learn').KMeans
adjust_text = ensure_package('adjustText').adjust_text

CFG = CONFIG['bibliometrics']
TOP = CFG['top_n']


### Countries from author affiliations

COUNTRY_ALIASES = {
    'usa': 'United States', 'us': 'United States', 'u.s.a': 'United States',
    'united states of america': 'United States', 'uk': 'United Kingdom',
    'england': 'United Kingdom', 'scotland': 'United Kingdom', 'wales': 'United Kingdom',
    'northern ireland': 'United Kingdom', 'great britain': 'United Kingdom',
    'korea': 'South Korea', 'republic of korea': 'South Korea', 'south korea': 'South Korea',
    'p.r. china': 'China', "people's republic of china": 'China', 'pr china': 'China',
    'prc': 'China', 'taiwan': 'Taiwan', 'hong kong': 'China', 'iran': 'Iran',
    'russia': 'Russia', 'the netherlands': 'Netherlands', 'turkey': 'Türkiye',
    'turkiye': 'Türkiye', 'vietnam': 'Viet Nam', 'czech republic': 'Czechia',
}
US_STATES = {
    'AL', 'AK', 'AZ', 'AR', 'CA', 'CO', 'CT', 'DE', 'FL', 'GA', 'HI', 'ID', 'IL', 'IN',
    'IA', 'KS', 'KY', 'LA', 'ME', 'MD', 'MA', 'MI', 'MN', 'MS', 'MO', 'MT', 'NE', 'NV',
    'NH', 'NJ', 'NM', 'NY', 'NC', 'ND', 'OH', 'OK', 'OR', 'PA', 'RI', 'SC', 'SD', 'TN',
    'TX', 'UT', 'VT', 'VA', 'WA', 'WV', 'WI', 'WY', 'DC',
}
US_STATE_NAMES = {
    'alabama', 'alaska', 'arizona', 'arkansas', 'california', 'colorado', 'connecticut',
    'delaware', 'florida', 'georgia', 'hawaii', 'idaho', 'illinois', 'indiana', 'iowa',
    'kansas', 'kentucky', 'louisiana', 'maine', 'maryland', 'massachusetts', 'michigan',
    'minnesota', 'mississippi', 'missouri', 'montana', 'nebraska', 'nevada',
    'new hampshire', 'new jersey', 'new mexico', 'new york', 'north carolina',
    'north dakota', 'ohio', 'oklahoma', 'oregon', 'pennsylvania', 'rhode island',
    'south carolina', 'south dakota', 'tennessee', 'texas', 'utah', 'vermont', 'virginia',
    'washington', 'west virginia', 'wisconsin', 'wyoming', 'district of columbia',
}
_ALPHA3 = {c.alpha_3: getattr(c, 'common_name', c.name) for c in pycountry.countries}
_COUNTRY_NAMES = {}
for c in pycountry.countries:
    for name in (c.name, getattr(c, 'common_name', None), getattr(c, 'official_name', None)):
        if name:
            _COUNTRY_NAMES[name.lower()] = getattr(c, 'common_name', c.name)


def affiliation_country(affiliation):
    """Guess the country of an affiliation string, or None."""
    text = re.sub(r'\S+@\S+', '', affiliation)          # e-mail addresses
    text = re.sub(r'electronic address:.*', '', text, flags=re.I)
    text = re.sub(r'RINGGOLD:.*', '', text)
    parts = [p.strip(' .;') for p in text.split(',') if p.strip(' .;')]
    for part in reversed(parts[-3:]):
        clean = re.sub(r'[\d\-]+', ' ', part).strip(' .')
        key = re.sub(r'\s+', ' ', clean).lower()
        if key in COUNTRY_ALIASES:
            return COUNTRY_ALIASES[key]
        if key in _COUNTRY_NAMES:
            return _COUNTRY_NAMES[key]
        if clean in _ALPHA3 and part is parts[-1]:
            return _ALPHA3[clean]
        if key in US_STATE_NAMES and part is parts[-1] and key != 'georgia':
            return 'United States'
        # "Boston, MA 02115" style addresses
        tokens = clean.split()
        if tokens and tokens[0] in US_STATES and part is parts[-1]:
            return 'United States'
        for word in reversed(clean.split(' ')):
            if word.lower() in COUNTRY_ALIASES:
                return COUNTRY_ALIASES[word.lower()]
            if word.lower() in _COUNTRY_NAMES:
                return _COUNTRY_NAMES[word.lower()]
    return None


### Tables

def main_information(df):
    n_authors = Counter(a for au in df['authors'] for a in au if a != 'et al.')
    single = sum(1 for au in df['authors'] if len([a for a in au if a != 'et al.']) == 1)
    years = df['year'].dropna()
    by_year = years.value_counts().sort_index()
    span = years.max() - years.min()
    growth = ((by_year.iloc[-2] / by_year.iloc[0]) ** (1 / (by_year.index[-2] - by_year.index[0])) - 1) * 100
    info = [
        ('Timespan', f'{years.min()}–{years.max()}'),
        ('Documents', len(df)),
        ('Documents with abstract', int((df['abstract'] != '').sum())),
        ('Sources (journals)', df['journal'].nunique()),
        ('Annual growth rate % (first to last complete year)', round(growth, 2)),
        ('Authors', len(n_authors)),
        ('Authors of single-authored documents', single),
        ('Co-authors per document', round(sum(len(a) for a in df['authors']) / len(df), 2)),
        ('MeSH terms (unique)', len({clean_mesh(m) for ms in df['mesh'] for m in ms})),
        ("Author keywords (unique)", len({norm_keyword(k) for ks in df['keywords'] for k in ks})),
        ('Journal articles', int(df['pub_types'].map(lambda p: 'Journal Article' in p).sum())),
        ('Reviews', int(df['pub_types'].map(lambda p: 'Review' in p).sum())),
        ('Clinical trials', int(df['pub_types'].map(lambda p: any('Clinical Trial' in t for t in p)).sum())),
        ('Timespan in years', int(span)),
    ]
    return pd.DataFrame(info, columns=['Description', 'Result'])


def counts_table(items_per_doc, name):
    """Count in how many documents each item appears."""
    counts = Counter(item for items in items_per_doc for item in set(items))
    return pd.DataFrame(most_common(counts), columns=[name, 'Articles'])


### Lotka's law

def lotka(df):
    per_author = Counter(a for au in df['authors'] for a in au if a != 'et al.')
    dist = Counter(per_author.values())
    table = pd.DataFrame(sorted(dist.items()), columns=['Articles', 'Authors'])
    table['Observed frequency'] = table['Authors'] / table['Authors'].sum()
    # Fit log(f) = log(C) - beta * log(n)
    beta, logc = np.polyfit(np.log(table['Articles']), np.log(table['Observed frequency']), 1)
    beta = -beta
    table['Fitted frequency'] = np.exp(logc) / table['Articles'] ** beta
    # Theoretical Lotka (beta = 2, C = 6/pi^2)
    table["Lotka's law (β=2)"] = (6 / np.pi ** 2) / table['Articles'] ** 2
    return table, beta, np.exp(logc)


def plot_lotka(table, beta):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(table['Articles'], table['Observed frequency'], 'o', color=SERIES[0], ms=7,
            label='Observed')
    ax.plot(table['Articles'], table['Fitted frequency'], '-', color=SERIES[1], lw=2,
            label=f'Fitted (β = {beta:.2f})')
    ax.plot(table['Articles'], table["Lotka's law (β=2)"], '--', color=TEXT_2, lw=1.5,
            label="Lotka's law (β = 2)")
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Articles per author')
    ax.set_ylabel('Share of authors')
    ax.set_title("Author productivity and Lotka's law")
    ax.legend(frameon=False)
    fig.savefig(FIGURES / 'lotka_law.png')
    plt.close(fig)


### Networks

def cooccurrence_graph(items_per_doc, top_n):
    """Graph of the top_n most frequent items, edges weighted by co-occurrence."""
    freq = Counter(i for items in items_per_doc for i in set(items))
    ranked = [i for i, _ in most_common(freq, top_n)]
    keep = set(ranked)
    g = nx.Graph()
    for item in ranked:
        g.add_node(item, freq=freq[item])
    for items in items_per_doc:
        for a, b in itertools.combinations(sorted(set(items) & keep), 2):
            w = g[a][b]['weight'] + 1 if g.has_edge(a, b) else 1
            g.add_edge(a, b, weight=w)
    # Association strength (as in bibliometrix normalize = "association")
    for a, b, d in g.edges(data=True):
        d['association'] = d['weight'] / (freq[a] * freq[b])
    return g


def draw_network(g, title, path, communities=None, label_top=None, seed=SEED):
    fig, ax = plt.subplots(figsize=(11, 9))
    ax.axis('off')
    pos = nx.spring_layout(g, weight='weight', seed=seed, k=1.6 / np.sqrt(max(len(g), 1)))
    palette = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17',
               '#6a4ce2', '#ec4647']
    colors = []
    for n in g.nodes:
        if communities is None:
            colors.append(BLUE)
        else:
            c = communities.get(n, -1)
            colors.append(palette[c] if 0 <= c < len(palette) else '#9c9c9c')
    freq = np.array([g.nodes[n]['freq'] for n in g.nodes])
    sizes = 60 + 900 * (freq - freq.min()) / max(freq.max() - freq.min(), 1)
    weights = np.array([d['weight'] for _, _, d in g.edges(data=True)]) if g.number_of_edges() else np.array([])
    widths = 0.4 + 3 * weights / weights.max() if len(weights) else []
    nx.draw_networkx_edges(g, pos, ax=ax, width=widths, edge_color='#bdbdbd', alpha=0.6)
    nx.draw_networkx_nodes(g, pos, ax=ax, node_size=sizes, node_color=colors,
                           edgecolors='white', linewidths=1.5)
    labels = {n: n for n in g.nodes}
    if label_top:
        top = sorted(g.nodes, key=lambda n: (-g.nodes[n]['freq'], n))[:label_top]
        labels = {n: n for n in top}
    texts = [ax.text(*pos[n], lab, fontsize=8, color=TEXT, ha='center', va='center')
             for n, lab in labels.items()]
    adjust_text(texts, ax=ax, iter_lim=500)
    ax.set_title(title, loc='left', fontweight='bold')
    fig.savefig(path)
    plt.close(fig)


def louvain(g, weight='association', seed=SEED):
    comms = nx.community.louvain_communities(g, weight=weight, seed=seed, resolution=1.0)
    comms = sorted(comms, key=lambda c: (-sum(g.nodes[n]['freq'] for n in c), min(c)))
    return {n: i for i, c in enumerate(comms) for n in c}, comms


### Thematic map (Callon centrality and density)

def thematic_map(g, comms):
    rows = []
    for i, nodes in enumerate(comms):
        nodes = set(nodes)
        internal = sum(d['association'] for a, b, d in g.edges(data=True) if a in nodes and b in nodes)
        external = sum(d['association'] for a, b, d in g.edges(data=True) if (a in nodes) != (b in nodes))
        top = sorted(nodes, key=lambda n: (-g.nodes[n]['freq'], n))
        rows.append({
            'cluster': i + 1,
            'label': ' / '.join(top[:2]),
            'terms': '; '.join(top),
            'n_terms': len(nodes),
            'frequency': sum(g.nodes[n]['freq'] for n in nodes),
            'centrality': 10 * external,
            'density': 100 * internal / len(nodes),
        })
    return pd.DataFrame(rows)


def plot_thematic_map(tm):
    fig, ax = plt.subplots(figsize=(9, 7))
    palette = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17',
               '#6a4ce2', '#ec4647']
    size = 200 + 2500 * tm['frequency'] / tm['frequency'].max()
    colors = [palette[i] if i < len(palette) else '#9c9c9c' for i in range(len(tm))]
    ax.scatter(tm['centrality'], tm['density'], s=size, c=colors, alpha=0.85,
               edgecolors='white', linewidths=2)
    texts = [ax.text(r['centrality'], r['density'], r['label'], fontsize=8, color=TEXT,
                     ha='center', va='center') for _, r in tm.iterrows()]
    ax.margins(0.15)
    adjust_text(texts, ax=ax, iter_lim=500)
    ax.axvline(tm['centrality'].median(), color=TEXT_2, lw=1, ls='--')
    ax.axhline(tm['density'].median(), color=TEXT_2, lw=1, ls='--')
    kw = dict(transform=ax.transAxes, fontsize=9, color=TEXT_2, style='italic')
    ax.text(0.99, 0.99, 'Motor themes', ha='right', va='top', **kw)
    ax.text(0.01, 0.99, 'Niche themes', ha='left', va='top', **kw)
    ax.text(0.01, 0.01, 'Emerging or declining themes', ha='left', va='bottom', **kw)
    ax.text(0.99, 0.01, 'Basic themes', ha='right', va='bottom', **kw)
    ax.set_xlabel('Relevance degree (centrality)')
    ax.set_ylabel('Development degree (density)')
    ax.set_title(f"Thematic map: themes among the {CFG['theme_terms']} most frequent MeSH terms")
    fig.savefig(FIGURES / 'thematic_map.png')
    plt.close(fig)


### Thematic evolution

def thematic_evolution(df, mesh_docs, top=15):
    rows = []
    for _, _, label in PERIODS:
        mask = df['period'] == label
        n = int(mask.sum())
        counts = Counter(t for terms in mesh_docs[mask] for t in set(terms))
        for term, c in counts.items():
            rows.append({'period': label, 'term': term, 'articles': c, 'share': c / n})
    long = pd.DataFrame(rows)
    wide = long.pivot_table(index='term', columns='period', values='share', fill_value=0)
    wide = wide[[p[2] for p in PERIODS]]
    overall = Counter(t for terms in mesh_docs for t in set(terms))
    keep = [t for t, _ in most_common(overall, top)]
    return long, wide.loc[keep]


def plot_thematic_evolution(wide):
    fig, ax = plt.subplots(figsize=(9, 0.38 * len(wide) + 1.5))
    y = np.arange(len(wide))[::-1]
    h = 0.26
    for i, period in enumerate(wide.columns):
        ax.barh(y + (1 - i) * h, wide[period] * 100, height=h - 0.03, color=SERIES[i],
                label=period)
    ax.set_yticks(y, wide.index)
    ax.grid(axis='y', visible=False)
    ax.set_xlabel('Articles in the period with the MeSH term (%)')
    ax.set_title('Thematic evolution: most frequent MeSH terms by period')
    ax.legend(frameon=False, loc='lower right')
    fig.savefig(FIGURES / 'thematic_evolution.png')
    plt.close(fig)


### Conceptual structure (correspondence analysis)

def correspondence_analysis(mesh_docs, min_docs, n_clusters):
    freq = Counter(t for terms in mesh_docs for t in set(terms))
    terms = sorted(t for t, c in freq.items() if c >= min_docs)
    idx = {t: i for i, t in enumerate(terms)}
    docs = [d for d in mesh_docs if len(set(d) & set(terms)) >= 2]
    X = np.zeros((len(docs), len(terms)))
    for r, d in enumerate(docs):
        for t in set(d):
            if t in idx:
                X[r, idx[t]] = 1
    P = X / X.sum()
    r, c = P.sum(1), P.sum(0)
    S = (P - np.outer(r, c)) / np.sqrt(np.outer(r, c))
    U, sv, Vt = np.linalg.svd(S, full_matrices=False)
    inertia = sv ** 2 / (sv ** 2).sum()
    coords = (Vt[:2].T * sv[:2]) / np.sqrt(c)[:, None]  # principal coordinates of terms
    labels = KMeans(n_clusters=n_clusters, n_init=20, random_state=SEED).fit_predict(coords)
    out = pd.DataFrame({'term': terms, 'dim1': coords[:, 0], 'dim2': coords[:, 1],
                        'cluster': labels + 1, 'articles': [freq[t] for t in terms]})
    return out, inertia[:2], len(docs)


def plot_ca(ca, inertia):
    fig, ax = plt.subplots(figsize=(11, 8))
    palette = ['#257de0', '#f47230', '#00b894', '#6a4ce2', '#ec4647', '#008a17']
    for k, grp in ca.groupby('cluster'):
        ax.scatter(grp['dim1'], grp['dim2'], s=40, color=palette[(k - 1) % len(palette)],
                   label=f'Cluster {k}', edgecolors='white', linewidths=1)
    texts = [ax.text(r['dim1'], r['dim2'], r['term'], fontsize=7, color=TEXT)
             for _, r in ca.iterrows()]
    adjust_text(texts, ax=ax, iter_lim=500, arrowprops=dict(arrowstyle='-', color='#9c9c9c', lw=0.5))
    ax.axhline(0, color=TEXT_2, lw=0.8)
    ax.axvline(0, color=TEXT_2, lw=0.8)
    ax.set_xlabel(f'Dim 1 ({inertia[0] * 100:.1f}%)')
    ax.set_ylabel(f'Dim 2 ({inertia[1] * 100:.1f}%)')
    ax.set_title('Conceptual structure: correspondence analysis of MeSH terms')
    ax.legend(frameon=False)
    fig.savefig(FIGURES / 'conceptual_structure.png')
    plt.close(fig)


### Main

def main():
    df = load_corpus()
    print(f'Records read: {len(df)}')

    info = main_information(df)
    save_table(info, 'main_information.csv')
    print(info.to_string(index=False))

    # Annual production
    annual = df['year'].value_counts().sort_index().rename_axis('Year').reset_index(name='Articles')
    save_table(annual, 'annual_production.csv')
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(annual['Year'].astype(int), annual['Articles'], color=BLUE, width=0.8)
    ax.grid(axis='x', visible=False)
    ax.set_xlabel('Publication year')
    ax.set_ylabel('Articles')
    ax.set_title('Annual scientific production')
    last = int(annual['Year'].max())
    ax.annotate(f'{last}: partial year', (last, annual['Articles'].iloc[-1]),
                xytext=(-10, 25), textcoords='offset points', ha='right', fontsize=8,
                color=TEXT_2, arrowprops=dict(arrowstyle='-', color=TEXT_2, lw=0.8))
    fig.savefig(FIGURES / 'annual_production.png')
    plt.close(fig)

    # Authors, journals, countries, keywords
    authors = counts_table(df['authors'].map(lambda a: [x for x in a if x != 'et al.']), 'Author')
    save_table(authors, 'top_authors.csv')
    barh(authors.head(TOP).set_index('Author')['Articles'], f'Top {TOP} authors',
         'Articles', FIGURES / 'top_authors.png')

    journals = counts_table(df['journal'].map(lambda j: [j]), 'Journal')
    save_table(journals, 'top_journals.csv')
    barh(journals.head(TOP).set_index('Journal')['Articles'], f'Top {TOP} journals',
         'Articles', FIGURES / 'top_journals.png')

    countries_doc = df['affiliations'].map(lambda ads: [c for c in map(affiliation_country, ads) if c])
    first_country = df['affiliations'].map(lambda ads: affiliation_country(ads[0]) if ads else None)
    countries = counts_table(countries_doc, 'Country')
    corresp = first_country.value_counts().rename('First-author articles')
    countries = countries.merge(corresp, left_on='Country', right_index=True, how='left').fillna(0)
    countries['First-author articles'] = countries['First-author articles'].astype(int)
    save_table(countries, 'top_countries.csv')
    print(f"Articles with an identified country: {(countries_doc.map(len) > 0).sum()} of {len(df)}")
    barh(countries.head(TOP).set_index('Country')['Articles'],
         f'Top {TOP} countries (articles with at least one affiliation)', 'Articles',
         FIGURES / 'top_countries.png')

    mesh_docs = df['mesh'].map(lambda ms: [clean_mesh(m) for m in ms if clean_mesh(m) not in MESH_CHECK_TAGS])
    mesh = counts_table(mesh_docs, 'MeSH term')
    save_table(mesh, 'top_mesh_terms.csv')
    barh(mesh.head(TOP).set_index('MeSH term')['Articles'], f'Top {TOP} MeSH terms',
         'Articles', FIGURES / 'top_mesh_terms.png')

    kw_docs = df['keywords'].map(lambda ks: [norm_keyword(k) for k in ks])
    keywords = counts_table(kw_docs, 'Author keyword')
    save_table(keywords, 'top_author_keywords.csv')
    barh(keywords.head(TOP).set_index('Author keyword')['Articles'],
         f'Top {TOP} author keywords', 'Articles', FIGURES / 'top_author_keywords.png')

    # Lotka's law
    lotka_table, beta, c = lotka(df)
    save_table(lotka_table, 'lotka_law.csv')
    plot_lotka(lotka_table, beta)
    print(f"Lotka's law fit: beta = {beta:.2f}, C = {c:.2f}")

    # Co-authorship network
    authors_docs = df['authors'].map(lambda a: [x for x in a if x != 'et al.'])
    g_auth = cooccurrence_graph(authors_docs, CFG['network_authors'])
    g_auth.remove_nodes_from([n for n in list(g_auth) if g_auth.degree(n) == 0])
    comm_auth, _ = louvain(g_auth, weight='weight')
    draw_network(g_auth, f"Author collaboration network ({CFG['network_authors']} most productive authors)",
                 FIGURES / 'collaboration_network.png', communities=comm_auth)
    save_table(nx.to_pandas_edgelist(g_auth), 'collaboration_network_edges.csv')

    # Keyword (MeSH) co-occurrence network, thematic map
    # Themes = Louvain communities of the most frequent MeSH terms
    g_themes = cooccurrence_graph(mesh_docs, CFG['theme_terms'])
    comm_mesh, comms = louvain(g_themes)
    g_mesh = cooccurrence_graph(mesh_docs, CFG['network_terms'])
    draw_network(g_mesh, f"MeSH term co-occurrence network ({CFG['network_terms']} most frequent "
                 'terms, coloured by theme)', FIGURES / 'keyword_cooccurrence_network.png',
                 communities=comm_mesh)
    save_table(nx.to_pandas_edgelist(g_mesh), 'keyword_cooccurrence_edges.csv')

    tm = thematic_map(g_themes, comms)
    save_table(tm, 'thematic_map.csv')
    plot_thematic_map(tm)

    long, wide = thematic_evolution(df, mesh_docs)
    save_table(long.sort_values(['period', 'articles', 'term'], ascending=[True, False, True]),
               'thematic_evolution.csv')
    plot_thematic_evolution(wide)

    ca, inertia, n_docs = correspondence_analysis(mesh_docs, CFG['ca_min_articles'],
                                                  CFG['ca_clusters'])
    save_table(ca, 'conceptual_structure.csv')
    plot_ca(ca, inertia)
    print(f'Correspondence analysis: {len(ca)} MeSH terms, {n_docs} articles, '
          f'dims 1-2 explain {inertia.sum() * 100:.1f}% of inertia')


if __name__ == '__main__':
    main()
