# Run in order using run_all.py. Earlier tasks supply shared variables.

# Notebook cell 33
del X,V,T
gc.collect()
all_rows = np.arange(len(raw),dtype='int32')
ltr,lva,lte = split(all_rows)
leak = pipeline()
leak.fit(matrix(all_rows))
LX = transform(leak,ltr)
LV = transform(leak,lva)
LT = transform(leak,lte)
print('Naive shapes:',LX.shape,LV.shape,LT.shape)

# Notebook cell 34
for desc, key in [('Exact raw row including label',raw_pair),
                  ('Raw feature vector',raw_h), ('Model inputs',h)]:
    seen = np.isin(key[lte],key[ltr])
    print(desc,seen.sum(),'/',len(seen),f'({seen.mean():.2%})')

# Notebook cell 35
leaky, fit_time = fit_baseline('HGB',LX,y[ltr])
cut = threshold(y[lva],predict(leaky,LV))
leak_score = predict(leaky,LT)
naive = metrics(y[lte],leak_score,cut,fit_time,latency(leaky,LV))
compare = pd.DataFrame({'Clean':test.loc['HGB'],'Naive':naive})
compare['Delta'] = compare.Naive-compare.Clean
compare.to_csv(out/'leakage.csv')
print('Naive cut:',cut)
print(compare.round(7).to_string())
print('Naive attack share:',y[lte].mean())
print('Notebook runtime (s):', round(perf_counter()-start,1))
