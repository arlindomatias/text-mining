"""Shared helpers: package check, project paths and config, MEDLINE parsing and plot style.

The scripts run from a project folder (for example chemobrain_pubmed/), the way Snakemake runs
them: inputs and settings come from ./config.yaml, tables go to ./results, figures to ./plots
and downloads to ./cache. Run them through the project's Snakefile, or by hand from the
project folder, e.g. `python ../scripts/pubmed/topics.py`.
"""
import importlib
import re
import subprocess
import sys
from pathlib import Path


def ensure_package(import_name, pip_name=None):
    """Import a module; if it is not installed, install it with pip and import it again."""
    try:
        return importlib.import_module(import_name)
    except ImportError:
        pip_name = pip_name or import_name.split('.')[0]
        print(f"Installing {pip_name}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", pip_name])
        importlib.invalidate_caches()
        return importlib.import_module(import_name)


pd = ensure_package('pandas')
np = ensure_package('numpy')
ensure_package('matplotlib')
import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

yaml = ensure_package('yaml', 'pyyaml')

# Under Snakemake (script: directive) the script's output goes to the rule's log file
import __main__  # noqa: E402

_SNAKEMAKE = getattr(__main__, 'snakemake', None)
if _SNAKEMAKE is not None and len(_SNAKEMAKE.log):
    Path(_SNAKEMAKE.log[0]).parent.mkdir(parents=True, exist_ok=True)
    sys.stdout = sys.stderr = open(_SNAKEMAKE.log[0], 'w', encoding='utf-8', buffering=1)

### Project paths and configuration

ROOT = Path.cwd()
if not (ROOT / 'config.yaml').exists():
    sys.exit(f'No config.yaml in {ROOT}: run the scripts from a project folder '
             '(e.g. chemobrain_pubmed/).')
with open(ROOT / 'config.yaml', encoding='utf-8') as _f:
    CONFIG = yaml.safe_load(_f)

CORPUS = ROOT / CONFIG['input']['corpus']
TABLES = ROOT / 'results'
FIGURES = ROOT / 'plots'
CACHE = ROOT / 'cache'
for folder in (TABLES, FIGURES, CACHE):
    folder.mkdir(parents=True, exist_ok=True)

# Publication periods used to compare the corpus over time
PERIODS = [tuple(p) for p in CONFIG['periods']]
SEED = CONFIG.get('seed', 42)


def period_of(year):
    for start, end, label in PERIODS:
        if start <= year <= end:
            return label
    return None


### MEDLINE parsing

# Fields kept from each record; the ones in LIST_FIELDS can repeat.
LIST_FIELDS = {'AU', 'FAU', 'AD', 'MH', 'OT', 'PT', 'RN', 'LA'}
TEXT_FIELDS = {'PMID', 'TI', 'AB', 'DP', 'TA', 'JT', 'PL', 'SO'}


def read_medline(path=CORPUS):
    """Parse a PubMed export in MEDLINE format into a list of dicts (one per record).

    Each line starts with a 4-character tag and '- '; continuation lines start
    with six spaces. Records are separated by blank lines.
    """
    records, current, tag = [], {}, None
    with open(path, encoding='utf-8') as f:
        for raw in f:
            line = raw.rstrip('\n')
            if not line.strip():
                if current:
                    records.append(current)
                current, tag = {}, None
                continue
            if line.startswith('      ') and tag:
                # Continuation of the previous field
                value = line.strip()
                if isinstance(current.get(tag), list):
                    current[tag][-1] += ' ' + value
                elif tag in current:
                    current[tag] += ' ' + value
                continue
            tag, value = line[:4].strip(), line[6:].strip()
            if tag in LIST_FIELDS:
                current.setdefault(tag, []).append(value)
            elif tag in TEXT_FIELDS:
                current[tag] = value
            else:
                tag = None  # ignore this field and its continuation lines
    if current:
        records.append(current)
    return records


def load_corpus():
    """Return the corpus as a DataFrame with one row per article."""
    rows = []
    for rec in read_medline():
        year = re.match(r'\d{4}', rec.get('DP', ''))
        rows.append({
            'pmid': rec.get('PMID'),
            'year': int(year.group()) if year else None,
            'title': rec.get('TI', ''),
            'abstract': rec.get('AB', ''),
            'journal': rec.get('TA', ''),
            'journal_full': rec.get('JT', ''),
            'authors': rec.get('AU', []),
            'full_authors': rec.get('FAU', []),
            'affiliations': rec.get('AD', []),
            'mesh': rec.get('MH', []),
            'keywords': rec.get('OT', []),
            'pub_types': rec.get('PT', []),
            'language': rec.get('LA', []),
        })
    df = pd.DataFrame(rows)
    df['year'] = df['year'].astype('Int64')
    df['period'] = df['year'].map(lambda y: period_of(int(y)) if pd.notna(y) else None)
    return df


def clean_mesh(term):
    """'*Cognitive Dysfunction/chemically induced' -> 'Cognitive Dysfunction'."""
    return term.split('/')[0].lstrip('*').strip()


# MeSH "check tags" and very general headings that say little about the topic
MESH_CHECK_TAGS = {
    'Humans', 'Animals', 'Male', 'Female', 'Adult', 'Aged', 'Middle Aged',
    'Aged, 80 and over', 'Young Adult', 'Adolescent', 'Child', 'Child, Preschool',
    'Infant', 'Infant, Newborn', 'Mice', 'Rats', 'Rats, Sprague-Dawley',
    'Rats, Wistar', 'Mice, Inbred C57BL', 'Disease Models, Animal',
    'Cross-Sectional Studies', 'Prospective Studies', 'Retrospective Studies',
    'Longitudinal Studies', 'Surveys and Questionnaires', 'Treatment Outcome',
    'Time Factors', 'Follow-Up Studies', 'Case-Control Studies', 'Cohort Studies',
}


def most_common(counter, n=None):
    """Counter.most_common with ties broken alphabetically, so results are reproducible."""
    items = sorted(counter.items(), key=lambda kv: (-kv[1], str(kv[0])))
    return items if n is None else items[:n]


def norm_keyword(k):
    return re.sub(r'\s+', ' ', k.strip().lower())


### Plot style (single-series charts use one blue; text in neutral inks)

BLUE = '#257de0'
ORANGE = '#f47230'
AQUA = '#00b894'
SERIES = [BLUE, ORANGE, AQUA]
TEXT = '#191919'
TEXT_2 = '#666666'
GRID = '#e5e5e5'

plt.rcParams.update({
    'figure.dpi': 110,
    'savefig.dpi': 150,
    'savefig.bbox': 'tight',
    'font.size': 10,
    'text.color': TEXT,
    'axes.labelcolor': TEXT_2,
    'axes.edgecolor': GRID,
    'axes.grid': True,
    'grid.color': GRID,
    'grid.linewidth': 0.8,
    'axes.axisbelow': True,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'xtick.color': TEXT_2,
    'ytick.color': TEXT_2,
    'axes.titleweight': 'bold',
    'axes.titlesize': 12,
    'axes.titlelocation': 'left',
})


def barh(series, title, xlabel, path, color=BLUE, label_values=True):
    """Horizontal bar chart of a Series (index = labels), largest at the top."""
    s = series.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.28 * len(s) + 1.2))
    ax.barh(s.index.astype(str), s.values, color=color, height=0.7)
    ax.grid(axis='y', visible=False)
    if label_values:
        for i, v in enumerate(s.values):
            ax.text(v, i, f' {v:g}', va='center', fontsize=8, color=TEXT_2)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    fig.savefig(path)
    plt.close(fig)


def save_table(df, name, index=False):
    path = TABLES / name
    df.to_csv(path, index=index, encoding='utf-8')
    return path
