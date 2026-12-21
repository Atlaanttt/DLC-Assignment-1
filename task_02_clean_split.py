# Run in order using run_all.py. Earlier tasks supply shared variables.

# Notebook cell 11
labels = raw.Label.astype(str).str.replace(r'^Web Attack.*?([A-Za-z].*)$', r'Web Attack: \1', regex=True)
labels = labels.astype('category')
y = (labels != 'BENIGN').to_numpy(dtype='int8')
features = [c for c in cols if c not in copies and c != 'Destination Port']
for c in issues.index[issues.negative > 0]:
    if c not in features:
        continue
    if 'win' in c.lower():
        flag = c + ' missing'
        raw[flag] = (raw[c] < 0).astype('float32')
        features.append(flag)
    raw[c] = raw[c].clip(lower=0)
for c in issues.index[issues.Inf > 0]:
    raw[c] = raw[c].replace([np.inf, -np.inf], np.nan)
print('Before deduplication:', len(features), 'predictors')
print([s for s in labels.cat.categories if 'Web' in s])

# Notebook cell 12
h = hashes(raw, features)
extra, ambiguous = duplicates(h, labels.cat.codes)
keep = ~extra.to_numpy() & ~np.isin(h, ambiguous)
ids = np.flatnonzero(keep).astype('int32')
print('Before:',len(raw), '  Exact extras after column removal:', extra.sum())
print('Conflicting vectors:',len(ambiguous))
print('Remaining conflicting rows removed:', (~keep).sum()-extra.sum())
print('After:',len(ids), '  Attacks:',y[ids].sum())
assert len(np.unique(h[ids])) == len(ids)

# Notebook cell 13
def split(rows):
    # Stratify by the original family to keep rare attacks represented.
    a, rest = train_test_split(rows, test_size=.30, random_state=SEED,
                               stratify=labels.cat.codes.to_numpy()[rows])
    b, c = train_test_split(rest, test_size=.50, random_state=SEED,
                            stratify=labels.cat.codes.to_numpy()[rest])
    return a, b, c
tr, va, te = split(ids)
parts = dict(train=tr, validation=va, test=te)
manifest = Path('split_indices.npz')
if manifest.exists():
    with np.load(manifest) as saved:
        for name, ix in parts.items():
            np.testing.assert_array_equal(ix, saved[name])
else:
    np.savez_compressed(manifest, **parts)
counts = pd.DataFrame({k:[len(i),len(i)-y[i].sum(),y[i].sum()]
                       for k,i in parts.items()},index=['Rows','Benign','Attack'])
print(counts.to_string())

# Notebook cell 14
def overlaps(keys, splits):
    from itertools import combinations
    for a,b in combinations(splits,2):
        common = np.intersect1d(keys[splits[a]], keys[splits[b]])
        print(a, '/', b, len(common))
        assert len(common) == 0
overlaps(h, parts)

# Notebook cell 15
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import FunctionTransformer, StandardScaler

def pipeline():
    return make_pipeline(SimpleImputer(strategy='median'),
                         VarianceThreshold(0),
                         FunctionTransformer(np.log1p),
                         StandardScaler())

def matrix(ix):
    return np.column_stack([raw[c].to_numpy()[ix] for c in features])
def transform(pipe, ix):
    return np.vstack([pipe.transform(matrix(i)) for i in np.array_split(ix, 8)])

prep = pipeline()
X = prep.fit_transform(matrix(tr))
V = transform(prep, va)
T = transform(prep, te)
yt, yv = y[tr], y[va]
print(prep)
print('Shapes:', X.shape, V.shape, T.shape)
assert all(np.isfinite(x).all() for x in (X,V,T))
print('Training attack weight:', (len(yt)-yt.sum())/yt.sum())
gc.collect();
