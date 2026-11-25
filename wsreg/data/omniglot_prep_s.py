import os
import sys
import torch
from PIL import Image

root = sys.argv[1]
out = sys.argv[2]
size = int(sys.argv[3]) if len(sys.argv) > 3 else 28

def load_split(split):
    images = []
    labels = []
    names = []
    base = os.path.join(root, split)
    for alphabet in sorted(os.listdir(base)):
        for char in sorted(os.listdir(os.path.join(base, alphabet))):
            d = os.path.join(base, alphabet, char)
            idx = len(names)
            names.append(alphabet + "/" + char)
            for fn in sorted(os.listdir(d)):
                im = Image.open(os.path.join(d, fn)).convert("L").resize((size, size), Image.BILINEAR)
                t = 1.0 - torch.tensor(list(im.getdata()), dtype=torch.float32).view(size, size) / 255.0
                images.append(t)
                labels.append(idx)
    return torch.stack(images), torch.tensor(labels), names

xb, yb, nb = load_split("images_background")
xe, ye, ne = load_split("images_evaluation")
torch.save({"x_bg": xb, "y_bg": yb, "names_bg": nb, "x_ev": xe, "y_ev": ye, "names_ev": ne}, out)
print(xb.shape, len(nb), xe.shape, len(ne), float(xb.mean()), float(xb.max()))
