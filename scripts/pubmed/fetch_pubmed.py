#!/usr/bin/env python3
"""Download a PubMed search as a MEDLINE-format file with the NCBI E-utilities.

This is how a corpus like chemobrain_pubmed/data/abstracts.txt is built (the same file PubMed's
"Save > Format: PubMed" button produces). Example, from a project folder:

    python ../scripts/pubmed/fetch_pubmed.py "chemobrain OR chemotherapy-related cognitive impairment" -o data/new_corpus.txt

NCBI asks for a contact e-mail; set it in the NCBI_EMAIL environment variable
(optional). With an NCBI_API_KEY the rate limit rises from 3 to 10 requests/s.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

EUTILS = 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/'
BATCH = 200


def call(tool, **params):
    params.update({'tool': 'text-mining-script'})
    if os.getenv('NCBI_EMAIL'):
        params['email'] = os.environ['NCBI_EMAIL']
    if os.getenv('NCBI_API_KEY'):
        params['api_key'] = os.environ['NCBI_API_KEY']
    data = urlencode(params).encode()
    for attempt in range(4):
        try:
            with urlopen(Request(EUTILS + tool, data=data), timeout=120) as resp:
                return resp.read().decode('utf-8')
        except Exception as err:
            wait = 5 * (attempt + 1)
            print(f'  {tool} failed ({err}); retrying in {wait} s', file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError(f'{tool} did not answer after 4 attempts')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('term', help='PubMed query, as typed in the PubMed search box')
    parser.add_argument('-o', '--output', default='data/pubmed_medline.txt',
                        help='output file (default: data/pubmed_medline.txt)')
    parser.add_argument('--max', type=int, default=10000, help='maximum number of records')
    parser.add_argument('--force', action='store_true', help='overwrite the output file')
    args = parser.parse_args()

    out = Path(args.output)
    if out.exists() and not args.force:
        sys.exit(f'{out} already exists; use --force to overwrite it.')

    search = json.loads(call('esearch.fcgi', db='pubmed', term=args.term, usehistory='y',
                             retmax=0, retmode='json'))['esearchresult']
    count = min(int(search['count']), args.max)
    print(f'{search["count"]} records found for: {args.term}; downloading {count}')

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', encoding='utf-8', newline='\n') as f:
        for start in range(0, count, BATCH):
            text = call('efetch.fcgi', db='pubmed', query_key=search['querykey'],
                        WebEnv=search['webenv'], retstart=start,
                        retmax=min(BATCH, count - start), rettype='medline', retmode='text')
            f.write(text.strip('\n') + '\n\n')
            print(f'  {min(start + BATCH, count)}/{count}')
            time.sleep(0.4)
    print(f'Saved to {out}')


if __name__ == '__main__':
    main()
