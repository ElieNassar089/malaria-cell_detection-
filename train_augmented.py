"""
Malaria cell detection: CNN with data augmentation (stage 2).

Same model as train_baseline.py. The only change is how the training
images are prepared. Run it from the same folder as before:
    python train_augmented.py
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.metrics import classification_report

DATA_DIR = "data/cell_images"
IMG_SIZE = 64
BATCH_SIZE = 64
EPOCHS = 15            # augmentation makes learning slower, so train a bit longer
LR = 1e-3
SEED = 42

torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# --- 1. Data -----------------------------------------------------------
# Training images get random changes every time they are loaded, so the
# model never sees exactly the same picture twice. Cells have no "up" or
# "left", so flips and rotations are safe. Validation and test images must
# stay untouched, otherwise the scores would not be honest.
train_tfm = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(30),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),   # stain/lighting differences
    transforms.ToTensor(),
])
eval_tfm = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
])

# Two views of the same folder: one with augmentation, one without.
train_full = datasets.ImageFolder(DATA_DIR, transform=train_tfm)
eval_full = datasets.ImageFolder(DATA_DIR, transform=eval_tfm)
print("Classes:", train_full.class_to_idx)

# Split by index so the SAME images land in each split for both views.
# (The same seed as the baseline gives the same split, so the results compare fairly.)
n = len(train_full)
n_train, n_val = int(0.7 * n), int(0.15 * n)
perm = torch.randperm(n, generator=torch.Generator().manual_seed(SEED)).tolist()
train_idx = perm[:n_train]
val_idx = perm[n_train:n_train + n_val]
test_idx = perm[n_train + n_val:]

train_ds = Subset(train_full, train_idx)      # augmented
val_ds = Subset(eval_full, val_idx)           # clean
test_ds = Subset(eval_full, test_idx)         # clean
print(f"train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")

train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE)
test_dl = DataLoader(test_ds, batch_size=BATCH_SIZE)

# --- 2. Model (unchanged) ----------------------------------------------
class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)
            )
        self.features = nn.Sequential(block(3, 16), block(16, 32), block(32, 64))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * 8 * 8, 64), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(64, 2),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

model = SmallCNN().to(device)
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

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
                loss.backward()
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
    if va_acc > best_val:
        best_val = va_acc
        torch.save(model.state_dict(), "augmented_cnn.pt")

# --- 4. Final test report ----------------------------------------------
model.load_state_dict(torch.load("augmented_cnn.pt"))
model.eval()
preds, labels = [], []
with torch.no_grad():
    for x, y in test_dl:
        preds += model(x.to(device)).argmax(1).cpu().tolist()
        labels += y.tolist()
print(classification_report(labels, preds, target_names=train_full.classes))