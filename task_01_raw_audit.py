# Run in order using run_all.py. Earlier tasks supply shared variables.

# Notebook cell 1
import os, gc, time, hashlib, random, platform, zipfile
from pathlib import Path
from time import perf_counter
start = perf_counter()
os.environ['OMP_NUM_THREADS'] = '4'
os.environ['MKL_NUM_THREADS'] = '4'
import pandas as pd
import numpy as np
import sklearn, torch
from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import (average_precision_score as ap, roc_auc_score,
    confusion_matrix, precision_recall_curve)
from threadpoolctl import threadpool_limits
import matplotlib.pyplot as plt
SEED = 42
def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
set_seed(SEED)
torch.set_num_threads(4)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(platform.python_version(), pd.__version__, np.__version__, sklearn.__version__)
print(torch.__version__, torch.cuda.get_device_name() if device == 'cuda' else device)
data = Path('data')
out = Path('results')
out.mkdir(exist_ok=True)

# Notebook cell 3
archive = data / 'MachineLearningCSV.zip'
expected = (data / 'MachineLearningCSV.md5').read_text().split()[0]
if zipfile.is_zipfile(archive):
    with archive.open('rb') as f:
        digest = hashlib.file_digest(f, 'md5').hexdigest()
    assert digest == expected.lower()
    print('CIC archive MD5 verified:', digest)
else:
    archive = data / 'mirror.zip'
    with archive.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    assert digest == Path('mirror.sha256').read_text().split()[0]
    print('CIC reference MD5:',expected)
    print('Using the eight CSVs from the Kaggle mirror. SHA-256:',digest)

# Notebook cell 4
days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday']
def load_session(z, name):
    with z.open(name) as f:
        hdr = pd.read_csv(f, encoding='utf-8', encoding_errors='replace', nrows=0).columns
    with z.open(name) as f:
        df = pd.read_csv(f, encoding='utf-8', encoding_errors='replace', dtype={k: 'float32' for k in hdr[:-1]})
    df.columns = df.columns.str.strip()
    df['Label'] = df.Label.str.strip().astype('category')
    df['source'] = Path(name).name
    df['day'] = Path(name).name.split('-')[0]
    return df

with zipfile.ZipFile(archive) as z:
    files = sorted(n for n in z.namelist() if n.endswith('ISCX.csv')
                   and not Path(n).name.startswith('.'))
    assert len(files) == 8
    raw = pd.concat([load_session(z, f) for f in files], ignore_index=True)
for c in ['Label', 'source', 'day']:
    raw[c] = raw[c].astype('category')
cols = raw.columns[:-3].tolist()
assert raw[cols[0]].dtype == np.float32 and len(cols) == len(set(cols))
print(len(raw), 'rows,', len(cols), 'features')
print(raw.source.value_counts().to_string())

# Notebook cell 5
daily = pd.crosstab(raw.Label, raw.day)[days]
daily['Total'] = daily.sum(axis=1)
daily.loc['Total'] = daily.sum()
print(daily.to_string())
print('Broken separator:', [ascii(s) for s in daily.index if 'Web' in s][0])

# Notebook cell 6
def hashes(frame, names):
    # Hash in blocks so that a second full copy is never needed.
    def block(i):
        x = frame.iloc[i:i+100000][names]
        return pd.util.hash_pandas_object(x, index=False).to_numpy()
    return np.concatenate([block(i) for i in range(0, len(frame), 100000)])

def duplicates(h, labels):
    pairs = pd.DataFrame({'h': h, 'label': np.asarray(labels)})
    repeat = pairs.duplicated()
    unique = pairs.loc[~repeat, 'h']
    conflicts = unique[unique.duplicated()].unique()
    return repeat, conflicts
raw_h = hashes(raw, cols)
repeat, conflicts = duplicates(raw_h, raw.Label.cat.codes)
raw_pair = pd.util.hash_pandas_object(
    pd.DataFrame({'x':raw_h, 'label':raw.Label.cat.codes}), index=False).to_numpy()
print('Extra exact rows:', repeat.sum())
print('Vectors with multiple labels:', len(conflicts))
print('Rows in those groups:', np.isin(raw_h, conflicts).sum())

# Notebook cell 7
issues = pd.DataFrame(index=cols)
for c in cols:
    v = raw[c].to_numpy()
    issues.loc[c, ['NaN','Inf','negative']] = (
        np.isnan(v).sum(), np.isinf(v).sum(), (v < 0).sum())
issues = issues.astype(int)
constant = [c for c in cols if raw[c].nunique(dropna=False) == 1]
copies = {}
for j, c in enumerate(cols):
    for other in cols[:j]:
        if raw[c].iloc[:500].equals(raw[other].iloc[:500]) and raw[c].equals(raw[other]):
            copies[c] = other
            break
print(issues.loc[issues.sum(axis=1)>0].to_string())
print('Constant:', ', '.join(constant))
for c, original in copies.items():
    print(c, '=', original)

# Notebook cell 8
by_group = pd.DataFrame({'day':raw.day, 'label':raw.Label,
                         'extra':repeat, 'conflict':np.isin(raw_h, conflicts)})
for name, op in [('NaN', np.isnan), ('Inf', np.isinf), ('negative', lambda a: a < 0)]:
    for c in issues.index[issues[name]>0]:
        by_group[name+' '+c] = op(raw[c].to_numpy())
details = by_group.groupby(['day','label'], observed=True).sum()
details.to_csv(out/'audit_by_day_label.csv')
print(details.T.groupby(lambda k:k.split()[0]).sum().T.to_string())
del by_group

# Notebook cell 9
web = raw.Label.str.startswith('Web')
audit = pd.DataFrame([
    ('Flows',len(raw),'Eight sessions, five days'),
    ('Exact extras',repeat.sum(),'Copies can cross splits'),
    ('Conflicts',len(conflicts),'Same inputs, different labels'),
    ('NaN',issues.NaN.sum(),'Undefined measurements'),
    ('Infinity',issues.Inf.sum(),'Rates are not finite'),
    ('Negative',issues.negative.sum(),'Check units and sentinels'),
    ('Constants',len(constant),'No variation'),
    ('Copy columns',len(copies),'Repeated measurements'),
    ('Web rows',web.sum(),'Check separator encoding')
], columns=['Finding','Count','Interpretation'])
print(audit.to_string(index=False))
