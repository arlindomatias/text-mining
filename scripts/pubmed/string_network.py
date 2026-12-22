#!/usr/bin/env python3
"""Protein-protein interaction map of the genes/proteins found in the abstracts, from STRING.

Takes the genes that entities.py found in at least MIN_ARTICLES articles (orthologs
grouped by symbol), maps them to human STRING proteins, downloads their
interactions (combined score >= REQUIRED_SCORE) and their functional enrichment
(GO, KEGG, Reactome...), and draws the network with node size = number of
articles and colour = cluster (Louvain communities on the STRING scores).

Run entities.py first. STRING responses are cached in cache/string/.
"""
import sys

if 'snakemake' in globals():  # run by Snakemake (script: directive): find the shared modules
    sys.path.insert(0, snakemake.scriptdir)  # noqa: F821

import hashlib
import json
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from common import (CACHE, CONFIG, SEED, FIGURES, TABLES, TEXT, TEXT_2, ensure_package, pd, plt, np,
                    save_table)

nx = ensure_package('networkx')

API = 'https://string-db.org/api'
SPECIES = CONFIG['string']['species']        # 9606: human (rat/mouse genes -> human orthologs)
REQUIRED_SCORE = CONFIG['string']['score']   # 700: STRING "high confidence"
MIN_ARTICLES = CONFIG['string']['min_articles']
CALLER = 'text-mining-script'
CACHE_DIR = CACHE / 'string'
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Symbols that PubTator3 normalised to the wrong or an outdated gene in this corpus
SYMBOL_FIXES = {
    'COX2': 'PTGS2',     # "COX-2"/"cyclooxygenase-2" is PTGS2, not mitochondrial MT-CO2
    'DFNA34': 'NLRP3',   # old alias of NLRP3
    'IBA1': 'AIF1',      # microglial marker Iba1 is encoded by AIF1
    'TRP53-PS': 'TP53',  # "p53" linked to the mouse/rat p53 pseudogenes
    'P53-PS': 'TP53',
}
# Generic mentions ("Wnt") that PubTator3 linked to one family member
EXCLUDE = {'WNT2'}

PALETTE = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2',
           '#ec4647']


def string_call(method, fmt='json', **params):
    """POST to the STRING API, caching the answer by method and parameters."""
    params.update({'species': SPECIES, 'caller_identity': CALLER})
    key = method + '_' + hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()[:16]
    cached = CACHE_DIR / f'{key}.{fmt}'
    if cached.exists():
        data = cached.read_bytes()
    else:
        req = Request(f'{API}/{fmt}/{method}', data=urlencode(params).encode(),
                      headers={'User-Agent': CALLER})
        for attempt in range(4):
            try:
                with urlopen(req, timeout=180) as resp:
                    data = resp.read()
                break
            except Exception as err:
                wait = 5 * (attempt + 1)
                print(f'  STRING {method} failed ({err}); retrying in {wait} s')
                time.sleep(wait)
        else:
            raise RuntimeError(f'STRING {method} did not answer after 4 attempts')
        cached.write_bytes(data)
        time.sleep(1)  # STRING asks for one request per second
    return json.loads(data) if fmt == 'json' else data


def gene_articles():
    """Articles per (corrected) gene symbol, recounted from the annotations."""
    ann = pd.read_csv(TABLES / 'gene_annotations_full.csv', dtype={'pmid': str})
    ann['symbol'] = ann['name'].fillna(ann['identifier']).astype(str).str.upper()
    ann['symbol'] = ann['symbol'].replace(SYMBOL_FIXES)
    ann = ann[~ann['symbol'].isin(EXCLUDE)]
    return ann


def main():
    ann = gene_articles()
    counts = ann.groupby('symbol')['pmid'].nunique().sort_values(ascending=False)
    genes = counts[counts >= MIN_ARTICLES]
    print(f'{len(genes)} genes/proteins in >= {MIN_ARTICLES} articles')

    # Map symbols to human STRING identifiers
    mapped = pd.DataFrame(string_call('get_string_ids', identifiers='\r'.join(genes.index),
                                      limit=1, echo_query=1))
    mapped = mapped.rename(columns={'queryItem': 'symbol', 'stringId': 'string_id',
                                    'preferredName': 'string_name'})
    missing = sorted(set(genes.index) - set(mapped['symbol']))
    if missing:
        print('Not found in STRING:', ', '.join(missing))

    # Different symbols can map to the same protein: recount articles per protein
    sym2id = dict(zip(mapped['symbol'], mapped['string_id']))
    ann = ann[ann['symbol'].isin(sym2id)].assign(string_id=lambda d: d['symbol'].map(sym2id))
    nodes = (ann.groupby('string_id')
             .agg(n_articles=('pmid', 'nunique'), n_mentions=('mention', 'size'),
                  corpus_symbols=('symbol', lambda s: '; '.join(sorted(set(s)))))
             .reset_index()
             .merge(mapped[['string_id', 'string_name', 'annotation']].drop_duplicates('string_id'),
                    on='string_id'))
    nodes['annotation'] = nodes['annotation'].str.split(';').str[0]

    # Interactions among these proteins
    edges = pd.DataFrame(string_call('network', identifiers='\r'.join(nodes['string_id']),
                                     required_score=REQUIRED_SCORE))
    edges = edges.rename(columns={'preferredName_A': 'protein_A', 'preferredName_B': 'protein_B',
                                  'stringId_A': 'string_id_A', 'stringId_B': 'string_id_B',
                                  'score': 'combined_score'})
    edges = edges.drop_duplicates(['string_id_A', 'string_id_B'])
    keep = ['protein_A', 'protein_B', 'combined_score', 'escore', 'dscore', 'tscore',
            'ascore', 'pscore', 'nscore', 'fscore', 'string_id_A', 'string_id_B']
    edges = edges[[c for c in keep if c in edges.columns]].sort_values('combined_score',
                                                                       ascending=False)

    g = nx.Graph()
    for _, n in nodes.iterrows():
        g.add_node(n['string_name'], articles=n['n_articles'])
    for _, e in edges.iterrows():
        g.add_edge(e['protein_A'], e['protein_B'], weight=e['combined_score'])

    comms = nx.community.louvain_communities(g, weight='weight', seed=SEED)
    comms = sorted([c for c in comms if len(c) > 1], key=lambda c: (-len(c), min(c)))
    cluster = {n: i + 1 for i, c in enumerate(comms) for n in c}
    nodes['degree'] = nodes['string_name'].map(dict(g.degree()))
    nodes['cluster'] = nodes['string_name'].map(cluster).fillna(0).astype(int)
    nodes = nodes.sort_values('n_articles', ascending=False)
    save_table(nodes, 'string_nodes.csv')
    save_table(edges, 'string_interactions.csv')
    isolated = nodes.loc[nodes['degree'] == 0, 'string_name'].tolist()
    print(f'STRING network: {g.number_of_nodes()} proteins, {g.number_of_edges()} '
          f'interactions (score >= {REQUIRED_SCORE / 1000:.1f}), {len(comms)} clusters, '
          f'{len(isolated)} without interactions')
    print('Hubs:', ', '.join(nodes.sort_values('degree', ascending=False).head(10)['string_name']))

    draw_network(g, cluster, isolated)

    # STRING's own picture of the same network
    png = string_call('network', fmt='highres_image',
                      identifiers='\r'.join(nodes['string_id']), required_score=REQUIRED_SCORE,
                      network_flavor='confidence', hide_disconnected_nodes=1)
    (FIGURES / 'string_network_string_db.png').write_bytes(png)

    # Functional enrichment of the proteins (against the whole human genome)
    enr = pd.DataFrame(string_call('enrichment', identifiers='\r'.join(nodes['string_id'])))
    enr = enr.rename(columns={'number_of_genes': 'genes_in_set',
                              'number_of_genes_in_background': 'genes_in_background',
                              'p_value': 'p_value', 'fdr': 'fdr'})
    enr['proteins'] = enr['preferredNames'].map(lambda g: ', '.join(g) if isinstance(g, list) else g)
    enr = enr.drop(columns=['ncbiTaxonId', 'preferredNames', 'inputGenes'], errors='ignore')
    enr = enr[['category', 'term', 'description', 'genes_in_set', 'genes_in_background',
               'p_value', 'fdr', 'proteins']]
    enr = enr.sort_values(['category', 'fdr'])
    save_table(enr, 'string_enrichment.csv')
    plot_enrichment(enr)


def spread(pos, names, size, labels, fig, ax, pad=0.012, rounds=600, passes=6):
    """Push nodes apart until neither the circles nor the labels inside them overlap."""
    p = np.array([pos[n] for n in names], dtype=float)
    renderer = fig.canvas.get_renderer()
    box = np.array([[t.get_window_extent(renderer).width, t.get_window_extent(renderer).height]
                    for t in labels])
    for _ in range(passes):
        span = (p.max(0) - p.min(0)).max()
        scale = span / ax.get_window_extent().width   # data units per pixel
        radius = np.sqrt(size / np.pi) * fig.dpi / 72 * scale
        half = np.maximum(np.stack([radius, radius], 1), box * scale / 2) + pad * span
        for _ in range(rounds):
            moved = False
            for i, j in zip(*np.triu_indices(len(p), 1)):
                d = p[i] - p[j]
                over = half[i] + half[j] - np.abs(d)
                if over[0] > 1e-5 and over[1] > 1e-5:
                    k = 0 if over[0] < over[1] else 1   # separate along the shorter way out
                    step = np.copysign(over[k] / 2, d[k] if d[k] else 1.0)
                    p[i, k] += step
                    p[j, k] -= step
                    moved = True
            if not moved:
                break
    return dict(zip(names, p))


def pull_in(pos, names, power=0.45):
    """Bring the outlying nodes closer to the rest, keeping their direction and their order."""
    p = np.array([pos[n] for n in names], dtype=float)
    centre = p.mean(0)
    d = p - centre
    r = np.hypot(d[:, 0], d[:, 1])
    p = centre + d * (((r / r.max()) ** power) * r.max() / np.maximum(r, 1e-9))[:, None]
    return dict(zip(names, p))


def draw_network(g, cluster, isolated):
    sub = g.subgraph([n for n in g if n not in isolated])
    fig, ax = plt.subplots(figsize=(15, 13))
    ax.axis('off')
    pos = nx.spring_layout(sub, weight='weight', seed=7, k=7.0 / np.sqrt(len(sub)),
                           iterations=400)
    pos = pull_in(pos, list(sub))
    arts = np.array([sub.nodes[n]['articles'] for n in sub])
    sizes = 120 + 1600 * (arts - arts.min()) / max(arts.max() - arts.min(), 1)
    colors = [PALETTE[(cluster.get(n, 0) - 1) % len(PALETTE)] if cluster.get(n) else '#9c9c9c'
              for n in sub]
    texts = [ax.text(0, 0, n, fontsize=8.5, color=TEXT, ha='center', va='center',
                     fontweight='bold' if sub.nodes[n]['articles'] >= 10 else 'normal')
             for n in sub]
    pos = spread(pos, list(sub), sizes, texts, fig, ax)
    for n, text in zip(sub, texts):
        text.set_position(pos[n])
    w = np.array([d['weight'] for _, _, d in sub.edges(data=True)])
    nx.draw_networkx_edges(sub, pos, ax=ax, width=0.3 + 2.5 * (w - w.min()) / max(w.max() - w.min(), 1e-9),
                           edge_color='#bdbdbd', alpha=0.7)
    nx.draw_networkx_nodes(sub, pos, ax=ax, node_size=sizes, node_color=colors,
                           edgecolors='white', linewidths=1.5)
    ax.set_title('Protein interaction map (STRING, human) of the genes/proteins cited '
                 'in the abstracts', loc='left', fontweight='bold')
    note = (f'Node size: articles citing the protein. Colour: cluster. Edge width: STRING '
            f'combined score (≥ {REQUIRED_SCORE / 1000:.1f}).')
    if isolated:
        note += f'\nNo interaction with the others: {", ".join(isolated)}.'
    ax.text(0, -0.02, note, transform=ax.transAxes, fontsize=8.5, color=TEXT_2, va='top')
    fig.savefig(FIGURES / 'string_network.png')
    plt.close(fig)


def plot_enrichment(enr, top=10):
    cats = [('Process', 'GO biological process'), ('KEGG', 'KEGG pathways')]
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
    for ax, (cat, title) in zip(axes, cats):
        t = enr[enr['category'] == cat].nsmallest(top, 'fdr').iloc[::-1]
        if t.empty:
            ax.axis('off')
            continue
        y = -np.log10(t['fdr'])
        labels = t['description'].str.slice(0, 55)
        ax.barh(labels, y, color=PALETTE[0], height=0.7)
        ax.grid(axis='y', visible=False)
        for i, (v, k, n) in enumerate(zip(y, t['genes_in_set'], t['genes_in_background'])):
            ax.text(v, i, f' {k}/{n}', va='center', fontsize=8, color=TEXT_2)
        ax.set_xlabel('−log10(FDR)   (labels: proteins in the set / in the genome)')
        ax.set_title(title)
    fig.suptitle('Functional enrichment of the STRING protein set (top 10 by FDR)', x=0.01,
                 ha='left', fontweight='bold', fontsize=13)
    fig.tight_layout()
    fig.savefig(FIGURES / 'string_enrichment.png')
    plt.close(fig)


if __name__ == '__main__':
    main()
