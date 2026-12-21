# Run in order using run_all.py. Earlier tasks supply shared variables.

# Notebook cell 21
class Detector(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(width, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(32, 1))
    def forward(self,x):
        return self.layers(x).squeeze(1)

net = Detector(X.shape[1])
print(net.layers)
print('Trainable parameters:',sum(p.numel() for p in net.parameters()))

# Notebook cell 22
from copy import deepcopy
def tensor(x):
    return torch.as_tensor(x,device=device,dtype=torch.float32)

A, B, av, bv = map(tensor, [X,yt,V,yv])
weight = tensor((len(yt)-yt.sum())/yt.sum())
loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight)
def sync():
    if device == 'cuda':
        torch.cuda.synchronize()

@torch.no_grad()
def validate(net):
    net.eval()
    logits = torch.cat([net(x) for x in av.split(16384)])
    return loss_fn(logits,bv).item(), logits.sigmoid().cpu().numpy()

print('Device:', device, 'Positive weight:', weight.item())

# Notebook cell 23
def train_mlp(seed):
    set_seed(seed)
    net = Detector(X.shape[1]).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=0.003, weight_decay=1e-5)
    best, history = -1, []
    sync()
    t = perf_counter()
    for epoch in range(1, 21):
        net.train()
        total = torch.zeros((),device=device)
        for batch in torch.randperm(len(B),device=device).split(4096):
            opt.zero_grad()
            loss = loss_fn(net(A[batch]), B[batch])
            loss.backward()
            opt.step()
            total += loss.detach()*len(batch)
        val_loss, prob = validate(net)
        score = ap(yv, prob)
        history.append([seed,epoch,total.item()/len(B),val_loss,score])
        if score > best:
            best, at = score, epoch
            state = deepcopy(net.state_dict())
        elif epoch-at >= 3:
            break
    net.load_state_dict(state)
    sync()
    elapsed = perf_counter()-t
    torch.save(net.cpu().state_dict(),out/f'mlp_{seed}.pt')
    return net.to(device).eval(), history, [seed,at,best,elapsed]

models['MLP'], history, first = train_mlp(SEED)
seconds['MLP'] = first[-1]
valid['MLP'] = validate(models['MLP'])[1]
print('Seed, best epoch, val AP, seconds:', first)

# Notebook cell 24
runs = [first]
for seed in [43,44]:
    _, curve, result = train_mlp(seed)
    history.extend(curve)
    runs.append(result)
runs = pd.DataFrame(runs,columns=['Seed','Best epoch','Val AP','Fit s'])
curves = pd.DataFrame(history,columns=['Seed','Epoch','Train loss','Val loss','Val AP'])
curves.to_csv(out/'epochs.csv',index=False)
print(runs.to_string(index=False))
print(runs[['Val AP','Fit s']].agg(['mean','std']).to_string())
print('Total training seconds:',runs['Fit s'].sum())
del A,B,av,bv

# Notebook cell 25
fig, axes = plt.subplots(1,2,figsize=(9,3.1),layout='constrained')
main = curves[curves.Seed == SEED]
for col in ['Train loss','Val loss']:
    axes[0].plot(main.Epoch,main[col],'.-',label=col)
axes[0].set_ylabel('Weighted BCE per flow')
for seed, group in curves.groupby('Seed'):
    axes[1].plot(group.Epoch,group['Val AP'],'.-',label=str(seed))
axes[1].set_ylabel('Validation AP (fraction)')
for ax in axes:
    ax.set_xlabel('Epoch')
    ax.legend()
    ax.grid(alpha=.25)
fig.savefig(out/'learning.pdf',bbox_inches='tight')
plt.close(fig)
