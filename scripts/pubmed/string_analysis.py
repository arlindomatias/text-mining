#!/usr/bin/env python3
"""Further analyses of the STRING network built by string_network.py.

1. Centrality of each protein, and robustness of hubs and clusters to the score cut-off and to
   the text-mining channel (STRING mines PubMed too, so that channel is not independent here).
2. Functional enrichment of each cluster, against the genome and against the network itself.
3. Co-citation in the abstracts compared with STRING interactions.
4. Expansion: proteins outside the network, ranked by their links to it. Every value that is
   inferred, and not given by a source, is flagged.

Run string_network.py first. STRING responses are cached in cache/string/.
"""
import sys

if 'snakemake' in globals():  # run by Snakemake (script: directive): find the shared modules
    sys.path.insert(0, snakemake.scriptdir)  # noqa: F821

from common import (CONFIG, FIGURES, SEED, TABLES, TEXT, TEXT_2, ensure_package, np, pd, plt,
                    save_table)
from string_network import PALETTE, REQUIRED_SCORE, gene_articles, string_call

nx = ensure_package('networkx')
adjust_text = ensure_package('adjustText').adjust_text
stats = ensure_package('scipy.stats', 'scipy')
adjusted_rand_score = ensure_package('sklearn.metrics', 'scikit-learn').adjusted_rand_score

CFG = CONFIG['string']
CUT = REQUIRED_SCORE / 1000
CUTOFFS = CFG['cutoffs']
ALL = ['nscore', 'fscore', 'pscore', 'ascore', 'escore', 'dscore', 'tscore']
NO_TEXT = [c for c in ALL if c != 'tscore']
DIRECT = ['escore', 'dscore']   # experiments and curated databases
GREY = '#9c9c9c'


def combine(df, channels, prior=0.041):
    """STRING's combined score from a subset of its channels (formula of the STRING FAQ)."""
    s = (df[channels].astype(float).clip(lower=prior) - prior) / (1 - prior)
    p = 1 - (1 - s).prod(axis=1)
    return p + prior * (1 - p)


def colour(cluster):
    return PALETTE[(cluster - 1) % len(PALETTE)] if cluster else GREY


### 1. Centrality and robustness

def build_graph(names, pairs, scores):
    g = nx.Graph()
    g.add_nodes_from(names)
    g.add_weighted_edges_from((a, b, s) for (a, b), s in zip(pairs, scores))
    return g


def louvain(g, seed=SEED):
    comms = [c for c in nx.community.louvain_communities(g, weight='weight', seed=seed) if len(c) > 1]
    return {n: i for i, c in enumerate(comms) for n in c}


def ari(a, b):
    common = sorted(set(a) & set(b))
    return adjusted_rand_score([a[n] for n in common], [b[n] for n in common])


def centrality(nodes, edges):
    # Louvain depends on the order the nodes were added: string_network.py adds them by STRING id,
    # so the same order reproduces the clusters of string_nodes.csv exactly.
    names = nodes.sort_values('string_id')['string_name'].tolist()
    pairs = list(zip(edges['preferredName_A'], edges['preferredName_B']))
    text_free = combine(edges, NO_TEXT)
    graphs = {}
    for channels, score in (('all', edges['score']), ('no text mining', text_free)):
        for cut in CUTOFFS:
            ok = (score >= cut / 1000).to_numpy()
            graphs[channels, cut] = build_graph(names, [p for p, k in zip(pairs, ok) if k], score[ok])

    ref = graphs['all', REQUIRED_SCORE]
    base = dict(zip(nodes['string_name'], nodes['cluster']))
    base = {n: c for n, c in base.items() if c}
    big = ref.subgraph(max(nx.connected_components(ref), key=len))
    cen = nodes[['string_name', 'n_articles', 'cluster']].copy()
    for col, values in (('degree', dict(ref.degree())),
                        ('betweenness', nx.betweenness_centrality(ref)),
                        ('eigenvector', nx.eigenvector_centrality_numpy(big)),
                        ('degree_no_text_mining', dict(graphs['no text mining', REQUIRED_SCORE].degree()))):
        cen[col] = cen['string_name'].map(values)
    # eigenvector_centrality_numpy ends in the last digits of LAPACK, which vary between runs
    cen[['betweenness', 'eigenvector']] = cen[['betweenness', 'eigenvector']].round(6)
    cen = cen.sort_values(['degree', 'string_name'], ascending=[False, True])
    save_table(cen, 'string_centrality.csv')

    top = set(cen['string_name'].head(10))
    rows = []
    for (channels, cut), g in graphs.items():
        deg = pd.Series(dict(g.degree()))
        rows.append({
            'channels': channels, 'min_score': cut / 1000, 'interactions': g.number_of_edges(),
            'isolated': int((deg == 0).sum()),
            'largest_component': len(max(nx.connected_components(g), key=len)),
            'clusters': len(set(louvain(g).values())),
            'degree_spearman': stats.spearmanr(cen.set_index('string_name')['degree'].loc[deg.index], deg)[0],
            'top10_hubs_kept': len(top & set(deg.sort_index().sort_values(ascending=False, kind='stable').index[:10])),
            'cluster_ari': ari(base, louvain(g)),
        })
    rob = pd.DataFrame(rows)
    save_table(rob, 'string_robustness.csv')
    seeds = [ari(base, louvain(ref, s)) for s in range(100)]
    rho, p = stats.spearmanr(cen['n_articles'], cen['degree'])
    summary = {'degree_vs_articles_spearman': rho, 'degree_vs_articles_p': p,
               'cluster_ari_100_seeds_median': np.median(seeds), 'cluster_ari_100_seeds_min': min(seeds)}
    plot_centrality(cen, rob)
    plot_network(ref, cen)
    return cen, text_free, summary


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


def plot_network(g, cen):
    """The same network as string_network.py, by degree (size) and betweenness (colour)."""
    sub = g.subgraph([n for n in g if g.degree(n)])
    isolated = sorted(set(g) - set(sub))
    cen = cen.set_index('string_name')
    deg = np.array([cen.loc[n, 'degree'] for n in sub], dtype=float)
    bet = np.array([cen.loc[n, 'betweenness'] for n in sub], dtype=float)
    size = 120 + 1600 * deg / deg.max()
    cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list(
        'betweenness', ['#2166ac', '#ffffff', '#b2182b'])

    fig, ax = plt.subplots(figsize=(15, 13))
    ax.axis('off')
    pos = nx.spring_layout(sub, weight='weight', seed=7, k=7.0 / np.sqrt(len(sub)), iterations=400)
    pos = pull_in(pos, list(sub))
    texts = [ax.text(0, 0, n, fontsize=8.5, color=TEXT, ha='center', va='center',
                     fontweight='bold' if cen.loc[n, 'degree'] >= 25 else 'normal') for n in sub]
    pos = spread(pos, list(sub), size, texts, fig, ax)
    for n, text in zip(sub, texts):
        text.set_position(pos[n])
    w = np.array([d['weight'] for _, _, d in sub.edges(data=True)])
    nx.draw_networkx_edges(sub, pos, ax=ax, edge_color='#bdbdbd', alpha=0.7,
                           width=0.3 + 2.5 * (w - w.min()) / max(w.max() - w.min(), 1e-9))
    nodes = nx.draw_networkx_nodes(sub, pos, ax=ax, node_size=size,
                                   node_color=bet, cmap=cmap, vmin=bet.min(), vmax=bet.max(),
                                   edgecolors='#666666', linewidths=0.8)
    bar = fig.colorbar(nodes, ax=ax, fraction=0.025, pad=0.01)
    bar.set_label('Betweenness centrality', color=TEXT_2)
    bar.outline.set_visible(False)
    ax.set_title('Protein interaction map (STRING, human): connections and bridges', loc='left',
                 fontweight='bold')
    note = (f'Node size: STRING interactions of the protein (degree). Colour: betweenness, the share of '
            f'shortest paths through it (blue: lowest, white: middle, red: highest).\nEdge width: STRING '
            f'combined score (≥ {CUT:.1f}).')
    if isolated:
        note += f' No interaction with the others: {", ".join(isolated)}.'
    ax.text(0, -0.02, note, transform=ax.transAxes, fontsize=8.5, color=TEXT_2, va='top')
    fig.savefig(FIGURES / 'string_network_centrality.png')
    plt.close(fig)


def plot_centrality(cen, rob):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.8), gridspec_kw={'width_ratios': [1.3, 1, 1]})
    ax = axes[0]
    ax.scatter(cen['n_articles'], cen['degree'], s=45, color=[colour(c) for c in cen['cluster']],
               edgecolors='white')
    ax.set_xscale('log')
    ax.set_xticks([3, 5, 10, 20, 40, 70], ['3', '5', '10', '20', '40', '70'])
    ax.minorticks_off()
    show = cen[(cen['degree'].rank(ascending=False) <= 8) | (cen['n_articles'] >= 20)]
    adjust_text([ax.text(a, d, n, fontsize=8) for n, a, d in
            zip(show['string_name'], show['n_articles'], show['degree'])], ax=ax, iter_lim=500)
    ax.set_xlabel('Articles citing the protein (log scale)')
    ax.set_ylabel('STRING interactions')
    ax.set_title('Citations and connections')

    ax = axes[1]
    t = cen.nlargest(15, 'betweenness').iloc[::-1]
    ax.barh(t['string_name'], t['betweenness'], color=[colour(c) for c in t['cluster']], height=0.7)
    ax.grid(axis='y', visible=False)
    ax.set_xlabel('Betweenness')
    ax.set_title('Bridges between proteins')

    ax = axes[2]
    lab = rob['channels'] + ', ≥ ' + rob['min_score'].map('{:.1f}'.format)
    y = np.arange(len(rob))[::-1]
    ax.plot(rob['degree_spearman'], y, 'o', color=PALETTE[0], label='Degree (Spearman)')
    ax.plot(rob['cluster_ari'], y, 's', color=PALETTE[1], label='Clusters (adjusted Rand)')
    ax.set_yticks(y, lab)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel(f'Agreement with the main network (all, ≥ {CUT:.1f})')
    ax.set_title('Robustness')
    ax.legend(frameon=False, fontsize=8, loc='upper left', bbox_to_anchor=(0, -0.12), ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURES / 'string_centrality.png')
    plt.close(fig)


### 2. Enrichment by cluster

def cluster_enrichment(nodes):
    cats = ['Process', 'Function', 'Component', 'KEGG', 'RCTM', 'WikiPathways']
    background = '\r'.join(sorted(nodes['string_id']))
    out = []
    for c in sorted(set(nodes['cluster']) - {0}):
        ids = '\r'.join(sorted(nodes.loc[nodes['cluster'] == c, 'string_id']))
        gen = pd.DataFrame(string_call('enrichment', identifiers=ids, add_scores=1))
        net = pd.DataFrame(string_call('enrichment', identifiers=ids,
                                       background_string_identifiers=background),
                           columns=['category', 'term', 'fdr'])
        gen = gen.merge(net.rename(columns={'fdr': 'fdr_vs_network'}), on=['category', 'term'], how='left')
        out.append(gen[gen['category'].isin(cats)].assign(cluster=c))
    enr = pd.concat(out)
    enr['proteins'] = enr['preferredNames'].map(', '.join)
    enr = enr.rename(columns={'number_of_genes': 'genes_in_set', 'fdr': 'fdr_vs_genome',
                              'number_of_genes_in_background': 'genes_in_background'})
    enr = enr[enr['fdr_vs_genome'] < 0.05]
    enr = enr[['cluster', 'category', 'term', 'description', 'genes_in_set', 'genes_in_background',
               'strength', 'signal', 'fdr_vs_genome', 'fdr_vs_network', 'proteins']]
    enr = enr.sort_values(['cluster', 'signal', 'term'], ascending=[True, False, True])
    save_table(enr, 'string_cluster_enrichment.csv')

    clusters = sorted(enr['cluster'].unique())
    fig, axes = plt.subplots(-(-len(clusters) // 2), 2, figsize=(16, 3.6 * -(-len(clusters) // 2)),
                             squeeze=False)
    for ax in axes.flat[len(clusters):]:
        ax.axis('off')
    for ax, c in zip(axes.flat, clusters):
        t = distinct_terms(enr[(enr['cluster'] == c) & enr['category'].isin(['Process', 'KEGG', 'RCTM'])], 7)
        t = t.iloc[::-1]
        labels = t['description'].str.slice(0, 55) + ' [' + t['category'] + ']'
        ax.barh(labels, t['signal'], color=colour(c), height=0.7)
        for i, (v, k, n, f) in enumerate(zip(t['signal'], t['genes_in_set'], t['genes_in_background'],
                                             t['fdr_vs_network'])):
            ax.text(v, i, f' {k}/{n}' + (' *' if f < 0.05 else ''), va='center', fontsize=8, color=TEXT_2)
        ax.grid(axis='y', visible=False)
        members = nodes.loc[nodes['cluster'] == c, 'string_name']
        ax.set_title(f'Cluster {c}: {", ".join(members.head(4))}... ({len(members)} proteins)', fontsize=10)
        ax.set_xlabel('STRING signal (labels: proteins in the cluster / in the genome)')
    fig.text(0.01, -0.01, '* also enriched against the other proteins of the network (FDR < 0.05).',
             fontsize=9, color=TEXT_2)
    fig.tight_layout()
    fig.savefig(FIGURES / 'string_cluster_enrichment.png')
    plt.close(fig)


def distinct_terms(t, n):
    """First n terms, skipping those that share most of their proteins with one already taken."""
    kept, sets = [], []
    for i, prot in zip(range(len(t)), t['proteins']):
        s = set(prot.split(', '))
        if all(len(s & o) / len(s | o) <= 0.7 for o in sets):
            kept.append(i)
            sets.append(s)
        if len(kept) == n:
            break
    return t.iloc[kept]


### 3. Co-citation and STRING

def curveball(sets, rng, trades):
    """Shuffle who is cited where, keeping articles per protein and proteins per article."""
    for _ in range(trades):
        i, j = rng.choice(len(sets), 2, replace=False)
        a, b = sorted(sets[i] - sets[j]), sorted(sets[j] - sets[i])
        if a and b:
            pool = np.array(a + b)
            rng.shuffle(pool)
            both = sets[i] & sets[j]
            sets[i], sets[j] = both | set(pool[:len(a)].tolist()), both | set(pool[len(a):].tolist())


def cocitation(nodes, ann, edges, text_free):
    names = nodes['string_name'].tolist()
    articles = {p: k for k, p in enumerate(sorted(ann['pmid'].unique()))}
    sets = [set(ann.loc[ann['string_id'] == i, 'pmid'].map(articles)) for i in nodes['string_id']]
    iu = np.triu_indices(len(names), 1)

    def counts(ss):
        m = np.zeros((len(ss), len(articles)), dtype=int)
        for k, s in enumerate(ss):
            m[k, list(s)] = 1
        return (m @ m.T)[iu]

    observed = counts(sets)
    score = {frozenset(p): (s, t) for p, s, t in
             zip(zip(edges['preferredName_A'], edges['preferredName_B']), edges['score'], text_free)}
    pairs = pd.DataFrame([(names[i], names[j], *score.get(frozenset((names[i], names[j])), (np.nan, np.nan)))
                          for i, j in zip(*iu)],
                         columns=['protein_A', 'protein_B', 'string_score', 'string_score_no_text_mining'])
    linked = {'all channels': (pairs['string_score'] >= CUT).to_numpy(),
              'no text mining': (pairs['string_score_no_text_mining'] >= CUT).to_numpy()}

    # Null: same articles per protein and same proteins per article, random otherwise
    rng = np.random.default_rng(SEED)
    n_perm = CFG['permutations']
    shuffled = [set(s) for s in sets]
    curveball(shuffled, rng, 5000)
    total, null = np.zeros(len(observed)), {k: [] for k in linked}
    for _ in range(n_perm):
        curveball(shuffled, rng, 300)
        c = counts(shuffled)
        total += c
        for k, mask in linked.items():
            null[k].append(((c > 0) & mask).sum())

    rows = []
    for k, mask in linked.items():
        obs, nul = int(((observed > 0) & mask).sum()), np.array(null[k])
        rows.append({'string_channels': k, 'pairs': len(observed), 'cocited_pairs': int((observed > 0).sum()),
                     'string_pairs': int(mask.sum()), 'both': obs, 'both_expected': nul.mean(),
                     'both_null_2.5%': np.percentile(nul, 2.5), 'both_null_97.5%': np.percentile(nul, 97.5),
                     'p_permutation': (1 + (nul >= obs).sum()) / (n_perm + 1),
                     'string_share_if_cocited': mask[observed > 0].mean(),
                     'string_share_if_not_cocited': mask[observed == 0].mean()})
    test = pd.DataFrame(rows)
    save_table(test, 'string_cocitation_test.csv')

    pairs.insert(2, 'cocited_articles', observed)
    pairs.insert(3, 'expected_cocited_articles', total / n_perm)
    strong = linked['no text mining']
    pairs['group'] = np.select(
        [strong & (observed == 0), strong, ~linked['all channels'] & (observed >= 3)],
        ['STRING only', 'both', 'co-citation only'], 'other')
    pairs = pairs.sort_values(['expected_cocited_articles', 'protein_A', 'protein_B'],
                              ascending=[False, True, True])
    save_table(pairs, 'string_cocitation_pairs.csv')
    plot_cocitation(pairs)
    return test


def plot_cocitation(pairs):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
    ax = axes[0]
    bins = pd.cut(pairs['cocited_articles'], [-1, 0, 1, 2, 4, 10 ** 6], labels=['0', '1', '2', '3-4', '5+'])
    x = np.arange(len(bins.cat.categories))
    for k, (col, lab, colr) in enumerate((('string_score', 'All channels', PALETTE[0]),
                                          ('string_score_no_text_mining', 'Without text mining', PALETTE[1]))):
        share = 100 * (pairs[col] >= CUT).groupby(bins, observed=False).mean()
        ax.bar(x + (k - 0.5) * 0.38, share, 0.36, color=colr, label=lab)
    n = bins.value_counts().reindex(bins.cat.categories)
    ax.set_xticks(x, [f'{c}\n(n = {n[c]})' for c in n.index])
    ax.grid(axis='x', visible=False)
    ax.set_xlabel('Articles citing both proteins (n = protein pairs)')
    ax.set_ylabel(f'Pairs with STRING score ≥ {CUT:.1f} (%)')
    ax.set_title('Co-cited pairs and STRING interactions')
    ax.legend(frameon=False)

    ax = axes[1]
    t = pairs[pairs['group'] == 'STRING only'].head(15).iloc[::-1]
    ax.barh(t['protein_A'] + ' - ' + t['protein_B'], t['expected_cocited_articles'], color=PALETTE[2], height=0.7)
    ax.grid(axis='y', visible=False)
    ax.set_xlabel('Co-citations expected by chance (observed: 0)')
    ax.set_title('STRING interactions never co-cited in the corpus')
    fig.tight_layout()
    fig.savefig(FIGURES / 'string_cocitation.png')
    plt.close(fig)


### 4. Expansion

def partners(ids):
    """All STRING partners (score >= REQUIRED_SCORE) of a list of proteins, in batches."""
    ids = sorted(ids)
    parts = [pd.DataFrame(string_call('interaction_partners', identifiers='\r'.join(ids[i:i + 50]),
                                      required_score=REQUIRED_SCORE, limit=5000))
             for i in range(0, len(ids), 50)]
    df = pd.concat(parts).drop_duplicates(['stringId_A', 'stringId_B'])
    df['direct_score'] = combine(df, DIRECT)
    df['link'] = np.where(df['direct_score'] >= CUT, 'direct', 'inferred')
    return df


def expansion(nodes, ann_all):
    inside = set(nodes['string_id'])
    links = partners(inside)
    links = links[~links['stringId_B'].isin(inside)]
    direct = links[links['link'] == 'direct']
    n_direct = direct.groupby('stringId_B').size()
    chosen = n_direct[n_direct >= CFG['expand_min_links']].index

    # Direct partners of each candidate in the whole proteome: corrects for well-connected proteins
    whole = partners(chosen)
    degree = whole[whole['link'] == 'direct'].groupby('stringId_A').size()

    # Corpus citations of the candidates (genes under the citation cut-off of the network)
    symbols = sorted(ann_all['symbol'].unique())
    mapped = pd.DataFrame(string_call('get_string_ids', identifiers='\r'.join(symbols), limit=1, echo_query=1))
    ids = ann_all['symbol'].map(dict(zip(mapped['queryItem'], mapped['stringId'])))
    cited = ann_all.groupby(ids)['pmid'].nunique()

    links = links[links['stringId_B'].isin(chosen)]
    cluster = dict(zip(nodes['string_id'], nodes['cluster']))
    rows = []
    for i, d in links.groupby('stringId_B'):
        dl = d[d['link'] == 'direct']
        votes = dl['stringId_A'].map(cluster).value_counts()
        k, deg, n = len(dl), int(degree[i]), CFG['proteome']
        rows.append({
            'string_id': i, 'protein': d['preferredName_B'].iloc[0],
            'articles_in_corpus': int(cited.get(i, 0)), 'direct_links': k, 'inferred_links': len(d) - k,
            'direct_partners_in_proteome': deg,
            'fold_over_chance': k / (deg * len(inside) / n),
            'ranking_p': stats.hypergeom.sf(k - 1, n, len(inside), deg),
            'inferred_cluster': int(votes.sort_index().idxmax()), 'cluster_share': votes.max() / k,
            'linked_to_direct': ', '.join(sorted(dl['preferredName_A'])),
            'linked_to_inferred': ', '.join(sorted(d.loc[d['link'] == 'inferred', 'preferredName_A'])),
        })
    cand = pd.DataFrame(rows).sort_values(['ranking_p', 'protein']).reset_index(drop=True)
    cand.insert(0, 'rank', cand.index + 1)
    cand['relevance_to_chemobrain'] = np.where(cand['articles_in_corpus'] > 0,
                                               'cited, below the network cut-off', 'inferred, not cited')
    save_table(cand, 'string_expansion_candidates.csv')

    out = links.rename(columns={'preferredName_A': 'network_protein', 'preferredName_B': 'candidate',
                                'score': 'combined_score', 'link': 'link_evidence'})
    out = out[out['candidate'].isin(cand['protein'])].sort_values(
        ['candidate', 'link_evidence', 'combined_score', 'network_protein'], ascending=[True, True, False, True])
    save_table(out[['candidate', 'network_protein', 'link_evidence', 'combined_score', 'direct_score', *ALL]],
               'string_expansion_links.csv')
    plot_expansion(cand.head(CFG['expand_top']))
    return cand


def plot_expansion(top):
    t = top.iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 0.3 * len(t) + 1.8))
    colours = [colour(c) for c in t['inferred_cluster']]
    names = [n if a else f'{n} (i)' for n, a in zip(t['protein'], t['articles_in_corpus'])]
    ax.barh(names, t['direct_links'], color=colours, height=0.7)
    ax.barh(names, t['inferred_links'], left=t['direct_links'], color='white', edgecolor=colours,
            hatch='////', height=0.7, linewidth=0.8)
    for i, (d, n, a) in enumerate(zip(t['direct_links'], t['inferred_links'], t['articles_in_corpus'])):
        ax.text(d + n, i, f'  {a} article{"" if a == 1 else "s"}', va='center', fontsize=8, color=TEXT_2)
    ax.grid(axis='y', visible=False)
    ax.set_xlabel('Links to network proteins')
    ax.set_title('Candidates from STRING, outside the network')
    ax.text(0, -0.12, 'Solid: direct link (experiments or curated databases). Hatched: inferred link (text '
            'mining, co-expression, genomic context).\n(i): never cited in the corpus, so its relevance to '
            'chemobrain is inferred. Colour: inferred cluster.', transform=ax.transAxes, fontsize=8.5,
            color=TEXT_2, va='top')
    fig.savefig(FIGURES / 'string_expansion.png')
    plt.close(fig)


def main():
    nodes = pd.read_csv(TABLES / 'string_nodes.csv')
    ann_all = gene_articles()
    sym2id = {s: i for i, syms in zip(nodes['string_id'], nodes['corpus_symbols']) for s in syms.split('; ')}
    ann = ann_all[ann_all['symbol'].isin(sym2id)].assign(string_id=lambda d: d['symbol'].map(sym2id))
    edges = pd.DataFrame(string_call('network', identifiers='\r'.join(nodes['string_id']),
                                     required_score=min(CUTOFFS)))
    edges = edges.drop_duplicates(['stringId_A', 'stringId_B']).reset_index(drop=True)
    main_edges = pd.read_csv(TABLES / 'string_interactions.csv')
    assert (edges['score'] >= CUT).sum() == len(main_edges), 'STRING changed: rerun string_network'

    _, text_free, summary = centrality(nodes, edges)
    cluster_enrichment(nodes)
    test = cocitation(nodes, ann, edges, text_free)
    cand = expansion(nodes, ann_all)
    save_table(pd.DataFrame(summary.items(), columns=['measure', 'value']), 'string_network_summary.csv')
    print(summary)
    print(test.T.to_string())
    print(cand.head(15).to_string())


if __name__ == '__main__':
    main()
