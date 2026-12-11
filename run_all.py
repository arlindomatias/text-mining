#!/usr/bin/env python3
"""Run every analysis on data/abstracts.txt; results go to results/tables and results/figures."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / 'scripts'))

import bibliometrics  # noqa: E402
import entities  # noqa: E402
import string_network  # noqa: E402
import topics  # noqa: E402
import word_frequency  # noqa: E402

STEPS = [
    ('Bibliometrics', bibliometrics.main),
    ('Word frequency', word_frequency.main),
    ('Topic modelling', topics.main),
    ('Biomedical entities (PubTator3)', entities.main),
    ('Protein interaction map (STRING)', string_network.main),
]

if __name__ == '__main__':
    for name, step in STEPS:
        print(f'\n=== {name} ===')
        t0 = time.time()
        step()
        print(f'({time.time() - t0:.1f} s)')
    print('\nDone. See results/tables and results/figures.')
