# Run in order using run_all.py. Earlier tasks supply shared variables.

# Notebook cell 27
def threshold(truth, scores):
    p,r,t = precision_recall_curve(truth,scores)
    f = 2*p*r / np.maximum(p+r,1e-15)
    return float(t[np.argmax(f[:-1])])

@torch.no_grad()
def predict(model,x):
    if isinstance(model,nn.Module):
        return np.concatenate([model(tensor(b)).sigmoid().cpu().numpy()
                               for b in np.array_split(x,1+len(x)//16384)])
    return model.predict_proba(x)[:,1]

def latency(model, x):
    sample = x[:10000]
    predict(model,sample)
    times = []
    for i in range(7):
        t = perf_counter()
        predict(model,sample)
        times.append((perf_counter()-t)*1000)
    return np.median(times)

cuts = {k: threshold(yv,v) for k,v in valid.items()}
ms = {k: latency(m,V) for k,m in models.items()}
print(pd.DataFrame({'Val AP':{k:ap(yv,v) for k,v in valid.items()},
                    'Cut':cuts, 'Train s':seconds, 'ms/10k':ms}).to_string())

# Notebook cell 28
def metrics(truth, score, cut, train_s, infer_ms):
    tn,fp,fn,tp = confusion_matrix(truth,score>=cut).ravel()
    return dict(AP=ap(truth,score),F1=2*tp/(2*tp+fp+fn),
                Prec=tp/(tp+fp),Recall=tp/(tp+fn),FPR=fp/(fp+tn),
                ROC=roc_auc_score(truth,score),Acc=(tp+tn)/len(truth),
                Train_s=train_s,ms10k=infer_ms)

truth = y[te]
scores = {k:predict(m,T) for k,m in models.items()}
test = pd.DataFrame({k:metrics(truth,s,cuts[k],seconds[k],ms[k])
                     for k,s in scores.items()}).T
winner = test.AP.idxmax()
test.to_csv(out/'test.csv')
print(test.round(6).T.to_string())
print('Best test AP:',winner)

# Notebook cell 29
decisions = scores[winner] >= cuts[winner]
cm = confusion_matrix(truth, decisions)
print(pd.DataFrame(cm,index=['Actual benign','Actual attack'],
                   columns=['Pred. benign','Pred. attack']).to_string())
tn,fp,fn,tp = cm.ravel()
print('FP per million flows at test mix:',1e6*fp/len(truth))
print('FP per million benign flows:',1e6*fp/(tn+fp))

# Notebook cell 30
family = labels.iloc[te].reset_index(drop=True)
rec = pd.DataFrame({'Family':family, 'Hit':decisions})
rec = rec[truth==1].groupby('Family',observed=True).Hit.agg(['sum','size'])
rec.columns = ['Hit','Total']
rec['Miss'] = rec.Total-rec.Hit
rec['Recall'] = (rec.Hit/rec.Total).round(4).astype(str)
rare = rec.index.str.contains('Heartbleed|Sql Injection|Infiltration',case=False)
rec.loc[rare,'Recall'] = 'counts only'
rec.to_csv(out/'families.csv')
print(rec.sort_values('Miss',ascending=False).to_string())

# Notebook cell 31
err = pd.DataFrame({'Row':te, 'Label':family, 'Score':scores[winner],
                    'Duration_us':raw['Flow Duration'].to_numpy()[te],
                    'Fwd':raw['Total Fwd Packets'].to_numpy()[te],
                    'Bwd':raw['Total Backward Packets'].to_numpy()[te]})
err['Type'] = np.select([decisions & (truth==0),~decisions & (truth==1),
                         decisions],['FP','FN','TP'],default='TN')
errors = pd.concat([err[err.Type==k].sample(5,random_state=SEED)
                    for k in ['FN','FP']])
print(errors.round(5).to_string(index=False))
print(err.groupby('Type')[['Duration_us','Fwd','Bwd']].median().to_string())
errors.to_csv(out/'errors.csv',index=False)
