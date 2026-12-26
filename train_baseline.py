"""
Malaria cell detection: baseline CNN (stage 1).

Setup:
  1. Download "Malaria Cell Images Dataset" from Kaggle
     (search: iarunava cell-images-for-detecting-malaria).
  2. Unzip so you have:
       data/cell_images/Parasitized/*.png
       data/cell_images/Uninfected/*.png
  3. pip install torch torchvision scikit-learn
  4. python train_baseline.py
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from sklearn.metrics import classification_report

DATA_DIR = "data/cell_images"
IMG_SIZE = 64          # small images keep training fast on a laptop
BATCH_SIZE = 64
EPOCHS = 10
LR = 1e-3
SEED = 42

torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# --- 1. Data -----------------------------------------------------------
# Cells come in different sizes, so resize everything to 64x64.
tfm = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),                      # pixels -> [0, 1], shape (3, H, W)
])
full = datasets.ImageFolder(DATA_DIR, transform=tfm)
print("Classes:", full.class_to_idx)            # {'Parasitized': 0, 'Uninfected': 1}

n = len(full)
n_train, n_val = int(0.7 * n), int(0.15 * n)
n_test = n - n_train - n_val
train_ds, val_ds, test_ds = random_split(
    full, [n_train, n_val, n_test], generator=torch.Generator().manual_seed(SEED)
)
train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE)
test_dl = DataLoader(test_ds, batch_size=BATCH_SIZE)
print(f"train={n_train} val={n_val} test={n_test}")

# --- 2. Model ----------------------------------------------------------
# Each block: convolution finds local patterns, ReLU adds non-linearity,
# max-pool halves the image so the next layer sees a bigger area.
class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)
            )
        self.features = nn.Sequential(block(3, 16), block(16, 32), block(32, 64))
        # 64x64 -> 32 -> 16 -> 8, so 64 channels * 8 * 8 values
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * 8 * 8, 64), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(64, 2),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

model = SmallCNN().to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"Parameters: {n_params:,}")

loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=LR)

# --- 3. Train / evaluate -----------------------------------------------
def run_epoch(dl, train):
    model.train(train)
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits, y)
            if train:
                opt.zero_grad()
                loss.backward()                 # chain rule through every layer
                opt.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            count += len(y)
    return total_loss / count, correct / count

best_val = 0.0
for epoch in range(1, EPOCHS + 1):
    tr_loss, tr_acc = run_epoch(train_dl, True)
    va_loss, va_acc = run_epoch(val_dl, False)
    print(f"epoch {epoch:2d} | train loss {tr_loss:.3f} acc {tr_acc:.3f} "
          f"| val loss {va_loss:.3f} acc {va_acc:.3f}")
    if va_acc > best_val:                       # keep the best model by validation
        best_val = va_acc
        torch.save(model.state_dict(), "baseline_cnn.pt")

# --- 4. Final test report ----------------------------------------------
model.load_state_dict(torch.load("baseline_cnn.pt"))
model.eval()
preds, labels = [], []
with torch.no_grad():
    for x, y in test_dl:
        preds += model(x.to(device)).argmax(1).cpu().tolist()
        labels += y.tolist()
print(classification_report(labels, preds, target_names=full.classes))
import matplotlib.pyplot as plt

model.eval()

# --- 1. First-layer filters (16 filters, each 3x3 RGB) ---
w = model.features[0][0].weight.detach().cpu()        # (16, 3, 3, 3)
w = (w - w.min()) / (w.max() - w.min())               # scale to 0-1 for display
fig, axes = plt.subplots(2, 8, figsize=(12, 3))
for i, ax in enumerate(axes.flat):
    ax.imshow(w[i].permute(1, 2, 0)); ax.axis("off")
fig.suptitle("Layer 1 filters")
plt.show()

# --- 2. Feature maps for one cell, via a forward hook ---
acts = {}
def save(name):
    def hook(module, inp, out):
        acts[name] = out.detach().cpu()               # grab the layer's output
    return hook

model.features[0].register_forward_hook(save("block1"))   # (16, 32, 32)
model.features[2].register_forward_hook(save("block3"))   # (64, 8, 8)

img, label = test_ds[0]
pred = model(img.unsqueeze(0).to(device)).argmax(1).item()
print("true:", full.classes[label], "| predicted:", full.classes[pred])

fig, axes = plt.subplots(3, 8, figsize=(12, 5))
axes[0, 0].imshow(img.permute(1, 2, 0)); axes[0, 0].set_title("input")
for i in range(1, 8): axes[0, i].axis("off")
axes[0, 0].axis("off")
for i in range(8):
    axes[1, i].imshow(acts["block1"][0, i], cmap="viridis"); axes[1, i].axis("off")
    axes[2, i].imshow(acts["block3"][0, i], cmap="viridis"); axes[2, i].axis("off")
fig.suptitle("Row 2: block 1 feature maps | Row 3: block 3 feature maps")
plt.show()