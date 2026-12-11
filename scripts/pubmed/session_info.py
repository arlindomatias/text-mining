#!/usr/bin/env python3
"""Python and package versions of the analysis environment (appendix of the report)."""
import sys

if 'snakemake' in globals():  # run by Snakemake (script: directive)
    sys.path.insert(0, snakemake.scriptdir)  # noqa: F821
    OUT = snakemake.output[0]  # noqa: F821
else:
    OUT = 'reports/sessionInfo.txt'

import importlib.metadata as md  # noqa: E402
import os  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402

PACKAGES = ['pandas', 'numpy', 'matplotlib', 'scikit-learn', 'networkx', 'pycountry', 'adjustText',
            'PyYAML', 'markdown', 'snakemake']

lines = [f'Python {sys.version.split()[0]} ({platform.platform()})', '']
for name in PACKAGES:
    try:
        lines.append(f'{name:<14} {md.version(name)}')
    except md.PackageNotFoundError:
        pass
prefix = os.environ.get('CONDA_PREFIX')
if prefix:
    try:
        conda = os.environ.get('CONDA_EXE', 'conda')
        listing = subprocess.run([conda, 'list', '-p', prefix], capture_output=True, text=True,
                                 timeout=300).stdout
        lines += ['', f'conda list ({prefix}):', listing]
    except (OSError, subprocess.SubprocessError):
        pass

os.makedirs(os.path.dirname(OUT) or '.', exist_ok=True)
with open(OUT, 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines).rstrip() + '\n')
