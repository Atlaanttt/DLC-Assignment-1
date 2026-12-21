# Run in order using run_all.py. Earlier tasks supply shared variables.

# Notebook cell 17
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
limit = threadpool_limits(limits=4)
def make_model(name, value):
    if name == 'LR':
        return LogisticRegression(alpha=value, class_weight='balanced', max_iter=2000,
                                  tol=0.0001, random_state=SEED)
    return HistGradientBoostingClassifier(max_leaf_nodes=int(value), max_iter=80,
                 learning_rate=0.12, early_stopping=False, random_state=SEED)
sub, _ = train_test_split(np.arange(len(yt)), train_size=150000,
                          stratify=yt, random_state=SEED)
print('Tuning rows:',len(sub),'  Final training rows:',len(yt))

# Notebook cell 18
search = []
settings = {}
for name, values in {'LR':[100.0, 1.0], 'HGB':[15, 31]}.items():
    for v in values:
        model = make_model(name, v).fit(X[sub], yt[sub])
        score = ap(yv, model.predict_proba(V)[:,1])
        search.append([name, v, score])
    settings[name] = max(search[-len(values):], key=lambda r:r[2])[1]
grid = pd.DataFrame(search, columns=['Model','alpha or leaves','Val AP'])
print(grid.to_string(index=False))
print('Selected:', settings)

# Notebook cell 19
def fit_baseline(name, a, b):
    model = make_model(name, settings[name])
    t = perf_counter()
    model.fit(a,b)
    return model, perf_counter()-t
models, seconds, valid = {}, {}, {}
for name in settings:
    models[name], seconds[name] = fit_baseline(name, X, yt)
    valid[name] = models[name].predict_proba(V)[:,1]
    print(name, 'seconds:', round(seconds[name],3), 'val AP:',ap(yv,valid[name]))
