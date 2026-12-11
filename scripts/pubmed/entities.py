#!/usr/bin/env python3
"""Biomedical named-entity annotation of the abstracts with PubTator3 (NCBI).

PubTator3 has pre-computed annotations (genes, diseases, chemicals, species,
mutations, cell lines) for every PubMed article, so the annotations are fetched
by PMID instead of sending the text to an annotation server. Raw responses are
cached in cache/pubtator/, so the script only downloads them once.

Outputs gene/protein mention counts by mention text, by NCBI Gene ID
(grouping synonyms) and by gene symbol (grouping orthologs across species), counts for the other entity types, and the full table of
annotations with each article's title and year.
"""
import sys

if 'snakemake' in globals():  # run by Snakemake (script: directive): find the shared modules
    sys.path.insert(0, snakemake.scriptdir)  # noqa: F821

import json
import time
from urllib.request import Request, urlopen

from common import (CACHE, CONFIG, FIGURES, SERIES, barh, load_corpus, pd, plt, save_table)

API = 'https://www.ncbi.nlm.nih.gov/research/pubtator3-api/publications/export/biocjson'
BATCH = CONFIG['entities']['pubtator_batch']   # PMIDs per request
PAUSE = 0.5        # seconds between requests (NCBI allows 3 requests per second)
CACHE_DIR = CACHE / 'pubtator'
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def fetch_batch(pmids):
    """Download PubTator3 BioC-JSON for a list of PMIDs, with retries."""
    url = f"{API}?pmids={','.join(pmids)}"  # titles and abstracts only
    for attempt in range(4):
        try:
            req = Request(url, headers={'User-Agent': 'text-mining-script'})
            with urlopen(req, timeout=120) as resp:
                return json.loads(resp.read().decode('utf-8'))
        except Exception as err:  # network errors, 429/5xx
            wait = 5 * (attempt + 1)
            print(f'  Request failed ({err}); retrying in {wait} s')
            time.sleep(wait)
    raise RuntimeError('PubTator3 did not answer after 4 attempts')


def get_documents(pmids):
    """Return PubTator3 documents for the PMIDs, using the cache when possible."""
    docs = {}
    missing = []
    for pmid in pmids:
        f = CACHE_DIR / f'{pmid}.json'
        if f.exists():
            docs[pmid] = json.loads(f.read_text(encoding='utf-8'))
        else:
            missing.append(pmid)
    if missing:
        print(f'Downloading annotations for {len(missing)} articles from PubTator3...')
    for i in range(0, len(missing), BATCH):
        batch = missing[i:i + BATCH]
        result = fetch_batch(batch)
        found = result.get('PubTator3', result if isinstance(result, list) else [])
        got = set()
        for doc in found:
            pmid = doc.get('_id', doc['id']).split('|')[0]   # '_id' is 'PMID|PMCID'
            got.add(pmid)
            docs[pmid] = doc
            (CACHE_DIR / f'{pmid}.json').write_text(json.dumps(doc), encoding='utf-8')
        # Remember PMIDs that PubTator3 does not have, so they are not asked for again
        for pmid in set(batch) - got:
            (CACHE_DIR / f'{pmid}.json').write_text(json.dumps({'id': pmid, 'passages': []}),
                                                   encoding='utf-8')
        print(f'  {min(i + BATCH, len(missing))}/{len(missing)}')
        time.sleep(PAUSE)
    return docs


def annotations_table(docs):
    rows = []
    for pmid, doc in docs.items():
        for passage in doc.get('passages', []):
            section = passage.get('infons', {}).get('type', '')
            for ann in passage.get('annotations', []):
                inf = ann.get('infons', {})
                loc = (ann.get('locations') or [{}])[0]
                rows.append({
                    'pmid': pmid,
                    'section': section,
                    'mention': ann.get('text', ''),
                    'type': inf.get('type', ''),
                    # '-' marks a mention PubTator3 could not link to a database entry
                    'identifier': inf.get('identifier') if inf.get('identifier') not in (None, '', '-') else None,
                    'name': inf.get('name') or None,
                    'start': loc.get('offset'),
                    'length': loc.get('length'),
                })
    return pd.DataFrame(rows)


def counts_by_id(ann):
    out = (ann.dropna(subset=['identifier'])
           .groupby(['identifier'])
           .agg(name=('name', lambda s: s.dropna().mode().iat[0] if s.notna().any() else None),
                n_mentions=('mention', 'size'),
                n_articles=('pmid', 'nunique'),
                mentions_found=('mention', lambda s: '; '.join(sorted(set(s), key=lambda m: (m.lower(), m)))))
           .reset_index()
           .sort_values(['n_articles', 'n_mentions'], ascending=False))
    return out


def main():
    df = load_corpus()
    df = df[(df['abstract'] != '') | (df['title'] != '')]
    pmids = df['pmid'].astype(str).tolist()
    docs = get_documents(pmids)
    ann = annotations_table({p: docs[p] for p in pmids if p in docs})
    print(f'Articles annotated: {ann["pmid"].nunique()} of {len(pmids)}; '
          f'annotations: {len(ann)}')

    # Entity types
    types = (ann.groupby('type').agg(n_mentions=('mention', 'size'),
                                     n_articles=('pmid', 'nunique'),
                                     n_entities=('identifier', 'nunique'))
             .sort_values('n_mentions', ascending=False).reset_index())
    save_table(types, 'entity_types.csv')
    print(types.to_string(index=False))

    # Genes / proteins, as in the BERN2 analysis
    genes = ann[ann['type'] == 'Gene']
    by_mention = (genes['mention'].value_counts().rename_axis('mention').reset_index(name='n_mentions')
                  .sort_values(['n_mentions', 'mention'], ascending=[False, True]))
    save_table(by_mention, 'gene_counts_by_mention.csv')
    gene_ids = counts_by_id(genes).rename(columns={'identifier': 'ncbi_gene_id'})
    save_table(gene_ids, 'gene_counts_by_id.csv')

    # NCBI Gene IDs are species-specific (human TNF 7124, rat Tnf 24835, mouse Tnf 21926);
    # group orthologs by upper-case symbol to count a gene across species.
    genes = genes.assign(symbol=genes['name'].fillna(genes['identifier']).str.upper())
    by_symbol = (genes.groupby('symbol')
                 .agg(n_mentions=('mention', 'size'), n_articles=('pmid', 'nunique'),
                      ncbi_gene_ids=('identifier', lambda s: '; '.join(sorted(set(s.dropna())))),
                      mentions_found=('mention', lambda s: '; '.join(sorted(set(s), key=lambda m: (m.lower(), m)))))
                 .reset_index()
                 .sort_values(['n_articles', 'n_mentions'], ascending=False))
    save_table(by_symbol, 'gene_counts_by_symbol.csv')
    print('Top genes (all species):', ', '.join(by_symbol.head(15)['symbol']))

    meta = df[['pmid', 'title', 'year']].astype({'pmid': str})
    save_table(genes.merge(meta, on='pmid', how='left'), 'gene_annotations_full.csv')

    # Other entity types
    figures = {}
    for etype in ['Gene', 'Disease', 'Chemical', 'Species', 'CellLine', 'Variant']:
        sub = ann[ann['type'] == etype]
        if sub.empty:
            continue
        table = counts_by_id(sub)
        if etype != 'Gene':
            save_table(table, f'{etype.lower()}_counts_by_id.csv')
            figures[etype] = table
    figures['Gene'] = by_symbol.rename(columns={'symbol': 'name', 'ncbi_gene_ids': 'identifier'})

    save_table(ann.merge(meta[['pmid', 'year']], on='pmid', how='left'), 'all_annotations.csv')

    # Top entities of the three main types, side by side
    fig, axes = plt.subplots(1, 3, figsize=(17, 7))
    for ax, etype, color in zip(axes, ['Gene', 'Chemical', 'Disease'], SERIES):
        t = figures[etype].head(20).iloc[::-1]
        labels = t['name'].fillna(t['identifier']).astype(str).str.slice(0, 35)
        ax.barh(labels, t['n_articles'], color=color, height=0.7)
        ax.grid(axis='y', visible=False)
        for i, v in enumerate(t['n_articles']):
            ax.text(v, i, f' {v}', va='center', fontsize=8, color='#666666')
        ax.set_title({'Gene': 'Genes / proteins', 'Chemical': 'Chemicals and drugs',
                      'Disease': 'Diseases'}[etype])
        ax.set_xlabel('Articles')
    fig.suptitle('Most frequent biomedical entities (PubTator3), by number of articles',
                 x=0.01, ha='left', fontweight='bold', fontsize=13)
    fig.tight_layout()
    fig.savefig(FIGURES / 'top_entities.png')
    plt.close(fig)

    barh(by_symbol.head(30).set_index('symbol')['n_articles'],
         'Top 30 genes / proteins (PubTator3; human, rat and mouse orthologs grouped)', 'Articles',
         FIGURES / 'top_genes.png')


if __name__ == '__main__':
    main()
