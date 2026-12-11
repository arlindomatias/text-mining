#!/usr/bin/env python3
"""Word and bigram frequencies in titles and abstracts, overall and by period.

Only the title and abstract text is counted (not the MEDLINE tags, author
names or affiliations), and English stop words are removed.
"""
import sys

if 'snakemake' in globals():  # run by Snakemake (script: directive): find the shared modules
    sys.path.insert(0, snakemake.scriptdir)  # noqa: F821

import re
from collections import Counter

from common import (FIGURES, PERIODS, SERIES, barh, ensure_package, load_corpus, np,
                    pd, plt, save_table)

ENGLISH_STOP_WORDS = ensure_package('sklearn.feature_extraction.text',
                                    'scikit-learn').ENGLISH_STOP_WORDS

# Words that are frequent in any abstract and carry little meaning here
EXTRA_STOP_WORDS = {
    'study', 'studies', 'results', 'result', 'conclusion', 'conclusions', 'methods',
    'method', 'background', 'objective', 'objectives', 'aim', 'aims', 'purpose',
    'introduction', 'design', 'participants', 'using', 'used', 'use', 'based', 'showed',
    'shown', 'found', 'significant', 'significantly', 'compared', 'associated', 'including',
    'did', 'also', 'however', 'may', 'well', 'among', 'non', 'vs', 'two', 'three', 'one',
    'p', 'n', 'ci', 'et', 'al', 'nan', 'increased', 'decreased', 'reduced', 'effect',
    'effects', 'level', 'levels', 'group', 'groups', 'total', 'respectively', 'related',
}
STOP_WORDS = set(ENGLISH_STOP_WORDS) | EXTRA_STOP_WORDS
TOKEN = re.compile(r"[a-z][a-z0-9\-]*[a-z0-9]|[a-z]")


def tokenize(text):
    """Lower-case word tokens, without stop words, numbers or single letters."""
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP_WORDS and len(t) > 1]


def bigrams(tokens):
    return [f'{a} {b}' for a, b in zip(tokens, tokens[1:])]


def main():
    df = load_corpus()
    texts = (df['title'] + ' ' + df['abstract']).str.strip()
    tokens = texts.map(tokenize)
    df['n_words'] = (df['abstract'].str.split().str.len()).fillna(0).astype(int)

    stats = df.loc[df['abstract'] != '', 'n_words'].describe().round(1)
    save_table(stats.rename_axis('statistic').reset_index(name='words per abstract'),
               'abstract_length.csv')
    print('Words per abstract:', stats.to_dict())

    # Overall frequencies: total occurrences and number of articles
    total = Counter(t for toks in tokens for t in toks)
    docs = Counter(t for toks in tokens for t in set(toks))
    words = pd.DataFrame({'word': list(total), 'count': list(total.values())})
    words['articles'] = words['word'].map(docs)
    words = words.sort_values(['count', 'word'], ascending=[False, True])
    save_table(words, 'word_frequency.csv')
    barh(words.head(30).set_index('word')['count'], 'Most frequent words (titles + abstracts)',
         'Occurrences', FIGURES / 'top_words.png')

    total_bi = Counter(b for toks in tokens for b in bigrams(toks))
    docs_bi = Counter(b for toks in tokens for b in set(bigrams(toks)))
    bi = pd.DataFrame({'bigram': list(total_bi), 'count': list(total_bi.values())})
    bi['articles'] = bi['bigram'].map(docs_bi)
    bi = bi.sort_values(['count', 'bigram'], ascending=[False, True])
    save_table(bi, 'bigram_frequency.csv')
    barh(bi.head(30).set_index('bigram')['count'], 'Most frequent bigrams (titles + abstracts)',
         'Occurrences', FIGURES / 'top_bigrams.png')

    # Words per period, as occurrences per 1,000 words
    rows = []
    for _, _, label in PERIODS:
        mask = df['period'] == label
        c = Counter(t for toks in tokens[mask] for t in toks)
        n = sum(c.values())
        for w, k in c.items():
            rows.append({'period': label, 'word': w, 'count': k, 'per_1000_words': 1000 * k / n})
    by_period = pd.DataFrame(rows)
    save_table(by_period.sort_values(['period', 'count'], ascending=[True, False]),
               'word_frequency_by_period.csv')

    # Words whose relative frequency changed most between the first and last period
    wide = by_period.pivot_table(index='word', columns='period', values='per_1000_words',
                                 fill_value=0)
    first, last = PERIODS[0][2], PERIODS[-1][2]
    common = words.head(300)['word']
    change = (wide.loc[wide.index.isin(common), last] - wide.loc[wide.index.isin(common), first])
    change = change.sort_values()
    save_table(change.rename('change_per_1000_words').rename_axis('word').reset_index(),
               'word_change_first_vs_last_period.csv')
    sel = pd.concat([change.head(12), change.tail(12)])
    fig, ax = plt.subplots(figsize=(8, 7.5))
    colors = [SERIES[1] if v < 0 else SERIES[0] for v in sel.values]
    ax.barh(sel.index, sel.values, color=colors, height=0.7)
    ax.axvline(0, color='#666666', lw=0.8)
    ax.grid(axis='y', visible=False)
    ax.set_xlabel(f'Change in occurrences per 1,000 words ({first} → {last})')
    ax.set_title(f'Words that gained or lost ground ({first} vs {last})')
    fig.savefig(FIGURES / 'word_change_by_period.png')
    plt.close(fig)

    print('Top 15 words:', ', '.join(words.head(15)['word']))
    print('Top 10 bigrams:', ', '.join(bi.head(10)['bigram']))


if __name__ == '__main__':
    main()
