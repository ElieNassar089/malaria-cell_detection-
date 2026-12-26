"""
Malaria cell detection: quantization and efficiency comparison (v2).

Changes from the first version:
  - FP32 file size now includes the separate .onnx.data weights file
  - MobileNet INT8 uses per-channel quantization and percentile calibration
  - old .onnx files are deleted automatically before each run
  - you can run one model only:  python quantize_compare_v2.py mobilenet

Setup:  pip install onnx onnxruntime onnxscript
Run:    python quantize_compare_v2.py
"""
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
import onnxruntime as ort
from onnxruntime.quantization import (
    quantize_static, CalibrationDataReader, QuantType, QuantFormat,
    CalibrationMethod,
)

print(">>> Running quantize_compare_v2.py (size fix + per-channel percentile)")

DATA_DIR = "data/cell_images"
SEED = 42
BATCH_SIZE = 64
N_CALIB = 500          # images used to measure typical value ranges for INT8

# --- Model definitions (must match the training scripts) ---------------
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

def make_mobilenet():
    m = models.mobilenet_v3_small()               # our own weights get loaded below
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, 2)
    return m

# name, weights file, model builder, image size, uses ImageNet normalization
CONFIGS = [
    ("SmallCNN baseline", "baseline_cnn.pt", SmallCNN, 64, False),
    ("SmallCNN + augmentation", "augmented_cnn.pt", SmallCNN, 64, False),
    ("MobileNetV3-Small", "mobilenet.pt", make_mobilenet, 96, True),
]
if len(sys.argv) > 1:                              # e.g. "mobilenet" or "baseline"
    CONFIGS = [c for c in CONFIGS if sys.argv[1].lower() in c[1].lower()]
    print("Running only:", [c[0] for c in CONFIGS])

# --- Data: the same split as in training --------------------------------
n = len(datasets.ImageFolder(DATA_DIR))
n_train, n_val = int(0.7 * n), int(0.15 * n)
perm = torch.randperm(n, generator=torch.Generator().manual_seed(SEED)).tolist()
val_idx = perm[n_train:n_train + n_val]
test_idx = perm[n_train + n_val:]

def eval_tfm(size, use_norm):
    steps = [transforms.Resize((size, size)), transforms.ToTensor()]
    if use_norm:
        steps.append(transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]))
    return transforms.Compose(steps)

# --- Helpers -------------------------------------------------------------
def remove_if_exists(path):
    if os.path.exists(path):
        os.remove(path)

def export_onnx(model, size, path):
    model.eval()
    torch.onnx.export(
        model, torch.randn(1, 3, size, size), path,
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )

class CalibReader(CalibrationDataReader):
    """Feeds real images so INT8 knows each layer's typical value range."""
    def __init__(self, images, input_name):
        self.data = iter([{input_name: img[None].numpy()} for img in images])
    def get_next(self):
        return next(self.data, None)

def file_size_mb(path):
    size = os.path.getsize(path)
    if os.path.exists(path + ".data"):             # weights stored in a separate file
        size += os.path.getsize(path + ".data")
    return size / 1e6

def evaluate(path, test_dl, size):
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    preds, labels = [], []
    for x, y in test_dl:
        out = sess.run(None, {name: x.numpy()})[0]
        preds += out.argmax(1).tolist()
        labels += y.tolist()
    preds, labels = np.array(preds), np.array(labels)
    acc = (preds == labels).mean()
    recall = (preds[labels == 0] == 0).mean()      # class 0 = Parasitized
    frac_para = (preds == 0).mean()                # share predicted as Parasitized

    one = np.random.randn(1, 3, size, size).astype(np.float32)
    for _ in range(10):                            # warm-up
        sess.run(None, {name: one})
    t0 = time.time()
    for _ in range(100):
        sess.run(None, {name: one})
    ms = (time.time() - t0) / 100 * 1000
    return acc, recall, file_size_mb(path), ms, frac_para

# --- Run everything ------------------------------------------------------
rows = []
for label, weights, builder, size, use_norm in CONFIGS:
    if not os.path.exists(weights):
        print(f"Skipping {label}: {weights} not found")
        continue
    print(f"\n=== {label} ===")
    ds = datasets.ImageFolder(DATA_DIR, transform=eval_tfm(size, use_norm))
    test_dl = DataLoader(Subset(ds, test_idx), batch_size=BATCH_SIZE)
    calib_imgs = [ds[i][0] for i in val_idx[:N_CALIB]]

    model = builder()
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    tag = weights.replace(".pt", "")
    fp32_path, int8_path = f"{tag}_fp32.onnx", f"{tag}_int8.onnx"
    for p in (fp32_path, fp32_path + ".data", int8_path):
        remove_if_exists(p)                        # start clean every run

    export_onnx(model, size, fp32_path)
    print("Quantizing to INT8...")
    quantize_static(
        fp32_path, int8_path, CalibReader(calib_imgs, "input"),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
        per_channel=True,
        calibrate_method=CalibrationMethod.Percentile,
    )

    for version, path in [("FP32", fp32_path), ("INT8", int8_path)]:
        acc, rec, mb, ms, frac = evaluate(path, test_dl, size)
        rows.append((f"{label} ({version})", acc, rec, mb, ms))
        print(f"{version}: acc {acc:.3f} | parasitized recall {rec:.3f} | "
              f"{mb:.2f} MB | {ms:.2f} ms | predicted Parasitized: {frac:.1%}")

print("\n| Model | Accuracy | Parasitized recall | Size (MB) | CPU latency (ms) |")
print("|---|---|---|---|---|")
for name, acc, rec, mb, ms in rows:
    print(f"| {name} | {acc:.3f} | {rec:.3f} | {mb:.2f} | {ms:.2f} |")