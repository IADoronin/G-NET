import sys, os, json, torch
import torch.nn.functional as Fn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from wsreg.data.augmentations import handwriting_aug
from wsreg.data.image_classification import load_data
from wsreg.models import Net
torch.set_num_threads(1)
z = torch.load("runs/p2_conv64_924.pt"); net = Net(z["arch"], z["ncls"]); net.load_state_dict(z["state"]); net.eval()
d = load_data("/home/claude/data/omniglot28.pt")
x, y, names = d["x_ev"], d["y_ev"], d["names_ev"]
perm_ev = torch.randperm(659, generator=torch.Generator().manual_seed(2))
unseen = perm_ev[40:350]
R = json.load(open("runs/fsf_conv64_924_val_tta.json"))
bad = []
for r in R:
    t = r["cal_quantiles"]["0.999"]
    tp = sum(v > t for v in r["s_pos"]); fp = sum(v > t for v in r["s_neg_sorted_top"])
    p = tp / (tp + fp) if tp + fp else 0; rc = tp / len(r["s_pos"])
    if p < 0.75 or rc < 0.75:
        bad.append((r["char"], r["episode"], p, rc))
@torch.no_grad()
def feats(im):
    return Fn.normalize(net.body(im.reshape(-1, 1, 28, 28)), dim=1)
fig, axs = plt.subplots(len(bad), 10, figsize=(13, 1.45 * len(bad)))
for i, (c, e, p, rc) in enumerate(bad):
    seed = 100000 + c * 100 + e - 1
    egen = torch.Generator().manual_seed(seed)
    xc = x[y == c]; order = torch.randperm(xc.shape[0], generator=egen)
    xneg_all = x[torch.isin(y, unseen) & (y != c)]; yneg_all = y[torch.isin(y, unseen) & (y != c)]
    sel = torch.randperm(xneg_all.shape[0], generator=egen)[:1000]
    pos = xc[order[:2]]
    proto = Fn.normalize(torch.cat([feats(pos), feats(handwriting_aug(pos.repeat(64, 1, 1), torch.Generator().manual_seed(seed + 7)))]).mean(0, keepdim=True), dim=1)
    sp = (feats(xc[order[2:]]) @ proto.t()).squeeze(1); sn = (feats(xneg_all[sel]) @ proto.t()).squeeze(1)
    worst_pos = sp.argsort()[:3]; top_neg = sn.argsort(descending=True)[:5]
    imgs = [pos[0], pos[1]] + [xc[order[2:]][j] for j in worst_pos] + [xneg_all[sel][j] for j in top_neg]
    labs = ["опора 1", "опора 2"] + ["свой, низкая\nоценка"] * 3 + ["чужой: " + str(names[int(yneg_all[sel][j])]).split("/")[0].split("_(")[0][:10] for j in top_neg]
    for j in range(10):
        axs[i, j].imshow(imgs[j].reshape(28, 28), cmap="gray_r"); axs[i, j].set_xticks([]); axs[i, j].set_yticks([])
        axs[i, j].set_title(labs[j], fontsize=8)
    a, ch = str(names[c]).split("/")
    axs[i, 0].set_ylabel("%s %s\nэп.%d P %.2f R %.2f" % (a.split("_(")[0][:12], ch.replace("character", "№"), e, p, rc), fontsize=9, rotation=0, ha="right", va="center")
fig.suptitle("Новые символы (валидация), эпизоды, где precision или recall < 0.75: 2 опорные картинки, 3 своих картинки с самой низкой оценкой, 5 чужих с самой высокой", fontsize=11)
plt.tight_layout(); plt.savefig("fig_fs_failures.png", dpi=85); print(len(bad), "failing episodes")
