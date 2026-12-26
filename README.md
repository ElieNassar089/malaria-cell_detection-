Malaria Cell Detection: Small, Fast, Compressed CNNs
A PyTorch project that classifies microscope images of blood cells as parasitized or uninfected, and measures how small and fast the model can get without losing the ability to catch infected cells.

It compares three models, trains each in a different way, then compresses them with INT8 quantization and measures accuracy, recall, file size and CPU latency in one fair comparison.

Disclaimer: this is a learning project. It is not a medical device and must not be used to diagnose anyone.

Key finding
A small custom CNN (about 286K parameters) matches a pretrained MobileNetV3-Small on accuracy, compresses to INT8 with no loss, and ends up 0.31 MB in size. The same INT8 method badly damaged MobileNetV3-Small (Parasitized recall fell from 0.961 to 0.550). For this task the simpler model is the better engineering choice.

Dataset
NIH Malaria Cell Images (the Kaggle copy, about 27,558 images, two balanced classes). I split it randomly 70% train, 15% validation and 15% test, with a fixed seed so every model uses the identical split.

Images are resized to 64×64 for the custom CNN and 96×96 for MobileNet. The dataset is not included in this repository.

Models
Model	Training	Input	Parameters
SmallCNN baseline	From scratch, 10 epochs, Adam	64×64	~286K
SmallCNN + augmentation	From scratch, 15 epochs, flips, ±30° rotation, brightness and contrast jitter	64×64	~286K
MobileNetV3-Small	ImageNet weights, 3 epochs head only then 5 epochs fine-tuning, flips and color jitter	96×96	~1.5M
SmallCNN is three Conv, ReLU and MaxPool blocks followed by a small classifier with dropout.

Results
All numbers come from the same held-out test set (about 4,100 images). Class 0 is Parasitized, so Parasitized recall is the share of infected cells the model catches. Latency is single-image inference on my CPU through ONNX Runtime ([add your CPU model here]).

Model	Precision	Accuracy	Parasitized recall	Size (MB)	CPU latency (ms)
SmallCNN baseline, FP32		0.962	0.954	1.16*	~0.1
SmallCNN baseline, INT8		0.962	0.955	0.31	~0.1
SmallCNN + augmentation, FP32		0.956	0.939	1.16	0.09
SmallCNN + augmentation, INT8		0.956	0.941	0.31	0.10
MobileNetV3-Small, FP32		0.966	0.961	6.37	0.86
MobileNetV3-Small, INT8		0.766	0.550	2.04	0.54
*Same architecture as the augmented model, so the same size.

Best model to deploy: SmallCNN baseline, INT8. It is about 20x smaller than MobileNet FP32, roughly 9x faster, and within 0.004 accuracy of it.

Remarks: what worked and what didn't
What worked

A tiny CNN trained from scratch reaches about 0.96 accuracy on this dataset. The task is easy enough that a model 5x smaller than MobileNet performs almost as well.
INT8 quantization of SmallCNN was free: accuracy and recall were unchanged (differences of 0.001 to 0.002, which is noise), and the file shrank about 3.7x.
What didn't work

Data augmentation did not help. Parasitized recall went from 0.954 (baseline) to 0.939. Possible causes are that free rotation adds black corners, that the model is small, and that this dataset is already easy, but I did not test which. Differences this small can also be run-to-run noise.
MobileNetV3-Small INT8 failed. My first attempt (default static quantization) collapsed to 0.511 accuracy and 0.000 recall, meaning it predicted "Uninfected" for everything. Per-channel quantization with percentile calibration improved it to 0.766 accuracy and 0.550 recall, but that is still unusable: it misses 45% of infected cells. The model predicts Parasitized for only 28.2% of test images, against 50% true, and the numbers are mutually consistent (about 98% of its Parasitized predictions are correct), so the evaluation is sound and the error is a systematic shift toward "Uninfected."
Likely reasons for the MobileNet failure (not confirmed by per-layer analysis): depthwise convolutions with very different per-channel weight ranges, Hardswish and squeeze-and-excite blocks that are sensitive to rounding, error that builds up across many layers, and post-training quantization on a model that never saw rounding noise during training.
Transfer learning did not clearly beat the baseline. MobileNet FP32 scored 0.966 accuracy and 0.961 recall against 0.962 and 0.954 for the baseline. Both gaps are within what I'd expect from noise on a single run.
Bugs found along the way

My first size measurement was wrong: the newer PyTorch ONNX exporter stores weights in a separate .onnx.data file, so FP32 models looked tiny (0.02 MB and 0.32 MB). Real sizes were 1.16 MB and 6.37 MB. Version 2 of the script counts both files.
Quantized models embed their weights in the main file, so the INT8 sizes were correct from the start, which made the bug visible.
Limitations
Single runs. Every number comes from one training run with one seed and one split. Gaps of 0.01 or less should not be read as real differences. Multiple seeds with averaged results would fix this.
Random split, not patient-level. Cells from the same patient slide can appear in both train and test, which probably makes the scores optimistic. The model may do worse on images from a different lab, microscope or staining process. I have not tested this.
Recall is not clinical-grade. The best model catches about 95.5% of infected cells, which means roughly 1 in 22 is missed. For real screening that miss rate is too high.
Latency is hardware-specific. It was measured at batch size 1 on one CPU. SmallCNN is so small that INT8 gave no speedup; its benefit is file size only.
Post-training quantization only. I did not try quantization-aware training or keeping sensitive MobileNet layers in full precision.
Possible future work
Grad-CAM heatmaps to check that the model looks at the parasite and not at background artifacts.
Threshold recalibration to recover recall on the quantized MobileNet.
Per-layer sensitivity analysis to find which MobileNet layers break under INT8.
Repeat runs with several seeds and report mean and spread.
Patient-level splits, or evaluation on a second dataset.
A small Streamlit demo for uploading a cell image.
Project structure
train_baseline.py        # SmallCNN, from scratch
train_augmented.py       # SmallCNN with augmentation
train_mobilenet.py       # MobileNetV3-Small, transfer learning
quantize_compare_v2.py   # ONNX export, INT8 quantization, evaluation table
data/cell_images/        # dataset (not included)
How to reproduce
pip install torch torchvision scikit-learn onnx onnxruntime onnxscript

# put the dataset in data/cell_images/Parasitized and data/cell_images/Uninfected
python train_baseline.py
python train_augmented.py
python train_mobilenet.py
python quantize_compare_v2.py
Training saves baseline_cnn.pt, augmented_cnn.pt and mobilenet.pt, which the quantization script loads. Expect slightly different numbers on your machine because training starts from random weights.

What I learned
Reading shapes through a CNN, and how a convolution, pooling and a classifier fit together.
Why transfer learning is not automatically better than a small model on an easy task.
How INT8 quantization works, and why one architecture compresses well while another breaks.
Checking results for consistency before trusting them, which caught a size bug and ruled out an evaluation bug.