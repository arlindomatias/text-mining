#!/usr/bin/env python3
"""Topic modelling of titles + abstracts with TF-IDF and NMF.

Finds N_TOPICS topics, lists their top words and most representative articles,
and shows how the share of each topic changes over the publication periods.
"""
import sys

if 'snakemake' in globals():  # run by Snakemake (script: directive): find the shared modules
    sys.path.insert(0, snakemake.scriptdir)  # noqa: F821

from common import (CONFIG, FIGURES, SEED, PERIODS, SERIES, TEXT_2, ensure_package, load_corpus, np, pd,
                    plt, save_table)
from word_frequency import STOP_WORDS

text = ensure_package('sklearn.feature_extraction.text', 'scikit-learn')
decomposition = ensure_package('sklearn.decomposition', 'scikit-learn')

CFG = CONFIG['topics']
N_TOPICS = CFG['n_topics']
N_WORDS = CFG['n_words']


def main():
    df = load_corpus()
    df = df[df['abstract'] != ''].reset_index(drop=True)
    docs = df['title'] + '. ' + df['abstract']

    vectorizer = text.TfidfVectorizer(stop_words=list(STOP_WORDS), ngram_range=(1, 2),
                                      min_df=CFG['min_df'], max_df=CFG['max_df'], sublinear_tf=True,
                                      token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z\-]+[a-zA-Z]\b")
    X = vectorizer.fit_transform(docs)
    vocab = np.array(vectorizer.get_feature_names_out())
    print(f'TF-IDF matrix: {X.shape[0]} abstracts x {X.shape[1]} terms')

    nmf = decomposition.NMF(n_components=N_TOPICS, init='nndsvd', random_state=SEED,
                            max_iter=1000)
    W = nmf.fit_transform(X)
    H = nmf.components_

    # Topic labels from their top words
    rows = []
    for k in range(N_TOPICS):
        top = vocab[np.argsort(H[k])[::-1][:N_WORDS]]
        rows.append({'topic': k + 1, 'label': ', '.join(top[:3]), 'top_words': ', '.join(top)})
    topics = pd.DataFrame(rows)

    weights = W / np.maximum(W.sum(1, keepdims=True), 1e-12)
    df['topic'] = W.argmax(1) + 1
    df['topic_weight'] = weights.max(1).round(3)
    topics['articles'] = topics['topic'].map(df['topic'].value_counts()).fillna(0).astype(int)
    topics['share_%'] = (100 * weights.mean(0)).round(1)

    # Most representative article of each topic
    best = [df.loc[np.argmax(W[:, k]), ['pmid', 'title']] for k in range(N_TOPICS)]
    topics['example_pmid'] = [b['pmid'] for b in best]
    topics['example_title'] = [b['title'] for b in best]
    save_table(topics, 'topics.csv')
    save_table(df[['pmid', 'year', 'title', 'topic', 'topic_weight']], 'article_topics.csv')
    for _, r in topics.iterrows():
        print(f"Topic {r['topic']} ({r['articles']} articles): {r['top_words']}")

    # Top words per topic (small multiples)
    cols = 4
    rows_n = int(np.ceil(N_TOPICS / cols))
    fig, axes = plt.subplots(rows_n, cols, figsize=(16, 4.2 * rows_n))
    for k, ax in enumerate(axes.flat):
        if k >= N_TOPICS:
            ax.axis('off')
            continue
        order = np.argsort(H[k])[::-1][:10][::-1]
        ax.barh(vocab[order], H[k][order], color=SERIES[0], height=0.7)
        ax.grid(axis='y', visible=False)
        ax.set_xticks([])
        ax.set_title(f'Topic {k + 1}', fontsize=11)
    fig.suptitle('Topics found by NMF: top words (weight)', x=0.01, ha='left',
                 fontweight='bold', fontsize=13)
    fig.tight_layout()
    fig.savefig(FIGURES / 'topics_top_words.png')
    plt.close(fig)

    # Topic share by period (heatmap with values)
    share = pd.DataFrame(weights, columns=[f"{t['topic']}. {t['label']}" for _, t in topics.iterrows()])
    share['period'] = df['period']
    by_period = (share.groupby('period').mean().T[[p[2] for p in PERIODS]] * 100).round(1)
    save_table(by_period.rename_axis('topic').reset_index(), 'topic_share_by_period.csv')
    fig, ax = plt.subplots(figsize=(8.5, 0.5 * N_TOPICS + 1.5))
    im = ax.imshow(by_period.values, cmap='Blues', aspect='auto', vmin=0)
    ax.set_xticks(range(len(by_period.columns)), by_period.columns)
    ax.set_yticks(range(len(by_period)), by_period.index)
    ax.grid(False)
    vmax = by_period.values.max()
    for i in range(by_period.shape[0]):
        for j in range(by_period.shape[1]):
            v = by_period.values[i, j]
            ax.text(j, i, f'{v:.1f}%', ha='center', va='center', fontsize=9,
                    color='white' if v > 0.6 * vmax else '#191919')
    n_per = df['period'].value_counts()
    ax.set_xticks(range(len(by_period.columns)),
                  [f'{p}\n(n = {n_per.get(p, 0)})' for p in by_period.columns])
    ax.set_title('Average topic share by publication period')
    fig.colorbar(im, ax=ax, label='Mean topic share (%)', shrink=0.8)
    fig.savefig(FIGURES / 'topic_share_by_period.png')
    plt.close(fig)


if __name__ == '__main__':
    main()
