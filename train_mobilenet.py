"""
Malaria cell detection: MobileNetV3-Small with transfer learning (stage 3).

Idea: start from a network already trained on ImageNet (it knows edges,
textures, shapes) and adapt it to cells.
  Phase 1: freeze the pretrained part, train only the new final layer.
  Phase 2: unfreeze everything and fine-tune gently with a small learning rate.

Run from the malaria-project folder (needs internet the first time, to
download the pretrained weights):
    python train_mobilenet.py
"""
import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
from sklearn.metrics import classification_report

DATA_DIR = "data/cell_images"
IMG_SIZE = 96          # bigger than before: pretrained models like more pixels
BATCH_SIZE = 64
EPOCHS_HEAD = 3        # phase 1
EPOCHS_FINE = 5        # phase 2
SEED = 42

torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# --- 1. Data -----------------------------------------------------------
# Pretrained models expect ImageNet-style normalization.
norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

# Augmentation: flips and brightness only. No free rotation, because it
# adds black corners (a possible reason augmentation did not help before).
train_tfm = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    norm,
])
eval_tfm = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    norm,
])

train_full = datasets.ImageFolder(DATA_DIR, transform=train_tfm)
eval_full = datasets.ImageFolder(DATA_DIR, transform=eval_tfm)
print("Classes:", train_full.class_to_idx)

# Same seed and same index logic as before, so the split is identical.
n = len(train_full)
n_train, n_val = int(0.7 * n), int(0.15 * n)
perm = torch.randperm(n, generator=torch.Generator().manual_seed(SEED)).tolist()
train_idx = perm[:n_train]
val_idx = perm[n_train:n_train + n_val]
test_idx = perm[n_train + n_val:]

train_dl = DataLoader(Subset(train_full, train_idx), batch_size=BATCH_SIZE, shuffle=True)
val_dl = DataLoader(Subset(eval_full, val_idx), batch_size=BATCH_SIZE)
test_dl = DataLoader(Subset(eval_full, test_idx), batch_size=BATCH_SIZE)
print(f"train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}")

# --- 2. Model ----------------------------------------------------------
model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
# The original last layer outputs 1000 ImageNet classes. Replace it with 2.
model.classifier[3] = nn.Linear(model.classifier[3].in_features, 2)
model = model.to(device)

n_params = sum(p.numel() for p in model.parameters())
print(f"Parameters: {n_params:,}")

loss_fn = nn.CrossEntropyLoss()

def set_backbone_trainable(flag):
    for p in model.features.parameters():
        p.requires_grad = flag

# --- 3. Train / evaluate -----------------------------------------------
def run_epoch(dl, train, backbone_frozen=False):
    model.train(train)
    if backbone_frozen:
        model.features.eval()      # keep BatchNorm statistics of the pretrained part fixed
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits, y)
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            count += len(y)
    return total_loss / count, correct / count

best_val = 0.0
epoch_no = 0

def train_phase(name, epochs, lr, frozen):
    global opt, best_val, epoch_no
    set_backbone_trainable(not frozen)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    print(f"\n--- {name}: {sum(p.numel() for p in params):,} trainable parameters ---")
    for _ in range(epochs):
        epoch_no += 1
        tr_loss, tr_acc = run_epoch(train_dl, True, backbone_frozen=frozen)
        va_loss, va_acc = run_epoch(val_dl, False)
        print(f"epoch {epoch_no:2d} | train loss {tr_loss:.3f} acc {tr_acc:.3f} "
              f"| val loss {va_loss:.3f} acc {va_acc:.3f}")
        if va_acc > best_val:
            best_val = va_acc
            torch.save(model.state_dict(), "mobilenet.pt")

train_phase("Phase 1: train the new head only", EPOCHS_HEAD, 1e-3, frozen=True)
train_phase("Phase 2: fine-tune everything", EPOCHS_FINE, 1e-4, frozen=False)

# --- 4. Final test report ----------------------------------------------
model.load_state_dict(torch.load("mobilenet.pt"))
model.eval()
preds, labels = [], []
with torch.no_grad():
    for x, y in test_dl:
        preds += model(x.to(device)).argmax(1).cpu().tolist()
        labels += y.tolist()
print(classification_report(labels, preds, target_names=train_full.classes))

# --- 5. Efficiency numbers for your comparison table -------------------
size_mb = os.path.getsize("path") / 1e6
cpu_model = models.mobilenet_v3_small()
cpu_model.classifier[3] = nn.Linear(cpu_model.classifier[3].in_features, 2)
cpu_model.load_state_dict(torch.load("mobilenet.pt", map_location="cpu"))
cpu_model.eval()
x = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
with torch.no_grad():
    for _ in range(10):                       # warm-up
        cpu_model(x)
    t0 = time.time()
    for _ in range(100):
        cpu_model(x)
ms = (time.time() - t0) / 100 * 1000
print(f"Parameters: {n_params:,} | file size: {size_mb:.1f} MB | CPU latency: {ms:.1f} ms/image")