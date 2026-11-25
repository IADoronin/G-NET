import sys
import time
import torch
from wsreg.data.image_classification import load_data
from wsreg.tasks.classifier_training import eval_classifiers, N_TRAIN_POS, train_classifiers

data_path = sys.argv[1]
split = sys.argv[2]
n_tasks = int(sys.argv[3])
n_seeds = int(sys.argv[4])
steps = int(sys.argv[5])
out = sys.argv[6]
offset = int(sys.argv[7]) if len(sys.argv) > 7 else 0

torch.manual_seed(0)
d = load_data(data_path)
x, y = (d["x_bg"], d["y_bg"]) if split == "bg" else (d["x_ev"], d["y_ev"])
n_classes = int(y.max()) + 1
perm = torch.randperm(n_classes, generator=torch.Generator().manual_seed(1 if split == "bg" else 2))
task_ids = perm[offset:offset + n_tasks].tolist()
pool_ids = perm[:300].tolist() if split == "bg" else d["y_bg"].unique().tolist()

train_mask = torch.zeros(x.shape[0], dtype=torch.bool)
for c in range(n_classes):
    idx = (y == c).nonzero().squeeze(1)
    train_mask[idx[:N_TRAIN_POS]] = True

if split == "bg":
    pool_x = x[train_mask & torch.isin(y, torch.tensor(pool_ids))]
    pool_y = y[train_mask & torch.isin(y, torch.tensor(pool_ids))]
else:
    pool_x = d["x_bg"][torch.isin(d["y_bg"], torch.tensor(pool_ids))]
    pool_y = d["y_bg"][torch.isin(d["y_bg"], torch.tensor(pool_ids))]

all_P = []
all_task = []
all_auc = []
t0 = time.time()
for k, c in enumerate(task_ids):
    x_pos = x[(y == c) & train_mask]
    x_pos_test = x[(y == c) & ~train_mask]
    neg = pool_x[pool_y != c]
    P = train_classifiers(x_pos, neg, n_seeds, seed=1000 + c, steps=steps)
    neg_test = x[(~train_mask) & (y != c)]
    neg_test = neg_test[torch.randperm(neg_test.shape[0])[:1000]]
    aucs = eval_classifiers(P, x_pos_test, neg_test)
    all_P.append(P)
    all_task.append(torch.full((n_seeds,), c))
    all_auc.append(torch.tensor(aucs))
    if k % 10 == 0:
        print(k, c, "auc %.3f" % torch.tensor(aucs).mean(), "t %.0fs" % (time.time() - t0), flush=True)

torch.save({"P": torch.cat(all_P), "task": torch.cat(all_task), "auc": torch.cat(all_auc), "task_ids": task_ids, "split": split}, out)
print("done", torch.cat(all_P).shape, "mean auc %.3f" % torch.cat(all_auc).mean(), "t %.0fs" % (time.time() - t0))
