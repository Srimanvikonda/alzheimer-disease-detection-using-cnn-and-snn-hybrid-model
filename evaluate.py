


# import os
# import torch
# from torch.utils.data import DataLoader
# from dataset import EEGSpikeDataset
# from model import CSNN
# from tqdm import tqdm
# import numpy as np

# # --- Paths ---
# PROCESSED_DATA_DIR = os.path.join('data', 'processed_spikes')
# MODEL_PATH = "snn_alzheimer_model.pth"
# BATCH_SIZE = 8

# # --- Device ---
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print(f"\n⚙️ Using {device} for evaluation")

# # --- Dataset & DataLoader ---
# dataset = EEGSpikeDataset(processed_dir=PROCESSED_DATA_DIR)
# print(f"✅ Loaded dataset with {len(dataset)} samples")
# dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

# # --- Load Model ---
# sample_data, _ = dataset[0]
# num_channels = sample_data.shape[1] if len(sample_data.shape) > 1 else 1
# model = CSNN(num_channels=num_channels, num_classes=2).to(device)

# checkpoint = torch.load(MODEL_PATH, map_location=device)

# # Filter unexpected keys
# filtered_checkpoint = {k: v for k, v in checkpoint.items() if k in model.state_dict()}
# missing_keys = [k for k in model.state_dict().keys() if k not in checkpoint]
# if missing_keys:
#     print(f"⚠️ Missing keys in checkpoint: {missing_keys}")

# model.load_state_dict(filtered_checkpoint, strict=False)
# model.eval()
# print(f"✅ Model loaded successfully from {MODEL_PATH}")

# # --- Evaluation ---
# all_preds = []
# all_labels = []

# with torch.no_grad():
#     for data, labels in tqdm(dataloader, desc="Evaluating"):
#         data, labels = data.float().to(device), labels.to(device)

#         # Handle both 3D (batch, C, T) and 4D (batch, C, H, W) data
#         if data.dim() == 4:
#             mu = data.mean(dim=(1, 2, 3), keepdim=True)
#             sigma = data.std(dim=(1, 2, 3), keepdim=True) + 1e-6
#         elif data.dim() == 3:
#             mu = data.mean(dim=(1, 2), keepdim=True)
#             sigma = data.std(dim=(1, 2), keepdim=True) + 1e-6
#         else:
#             raise ValueError(f"Unexpected data shape: {data.shape}")

#         data = (data - mu) / sigma

#         outputs = model(data)
#         preds = torch.argmax(outputs, dim=1)

#         all_preds.append(preds.cpu())
#         all_labels.append(labels.cpu())

# all_preds = torch.cat(all_preds).numpy()
# all_labels = torch.cat(all_labels).numpy()

# # --- Metrics ---
# accuracy = (all_preds == all_labels).mean()
# precision = np.sum((all_preds == 1) & (all_labels == 1)) / (np.sum(all_preds == 1) + 1e-6)
# recall = np.sum((all_preds == 1) & (all_labels == 1)) / (np.sum(all_labels == 1) + 1e-6)
# f1 = 2 * (precision * recall) / (precision + recall + 1e-6)

# print("\n📊 --- Final Model Performance ---")
# print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
# print(f"Precision: {precision:.4f} ({precision*100:.2f}%)")
# print(f"Recall:    {recall:.4f} ({recall*100:.2f}%)")
# print(f"F1 Score:  {f1:.4f} ({f1*100:.2f}%)")


import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import pandas as pd
from dataset import EEGSpikeDataset
from model import CSNN

# ---------------- Configuration ----------------
PROCESSED_DATA_DIR = r"D:\SNN\snn_alzheimer_detection\data\processed_spikes"
MODEL_PATH = r"D:\SNN\snn_alzheimer_detection\snn_alzheimer_model.pth"
OUTPUT_PATH = r"D:\SNN\snn_alzheimer_detection\evaluation_results.csv"

BATCH_SIZE = 4

# ---------------- Device Setup ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"⚙️ Using {device} for evaluation")

# ---------------- Dataset ----------------
if not os.path.exists(PROCESSED_DATA_DIR):
    raise FileNotFoundError(f"❌ Processed data folder not found: {PROCESSED_DATA_DIR}")

dataset = EEGSpikeDataset(processed_dir=PROCESSED_DATA_DIR)
if len(dataset) == 0:
    raise ValueError("❌ No EEG spike data found in the processed folder. Run encode.py first!")

data_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
print(f"✅ Loaded dataset with {len(dataset)} samples")

# ---------------- Model Setup ----------------
num_channels = dataset[0][0].shape[1]
model = CSNN(num_channels=num_channels, num_classes=2).to(device)

# 🧩 Initialize FC layers with a dummy forward pass
dummy_data, _ = dataset[0]
dummy_data = dummy_data.unsqueeze(0).to(device)
_ = model(dummy_data)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"❌ Trained model not found at {MODEL_PATH}")

model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()
print(f"✅ Model loaded successfully from {MODEL_PATH}")

# ---------------- Evaluation ----------------
all_preds = []
all_labels = []

with torch.no_grad():
    for data, labels in tqdm(data_loader, desc="Evaluating"):
        data = data.to(device)
        outputs = model(data)
        _, preds = torch.max(outputs, 1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

# ---------------- Metrics ----------------
acc = accuracy_score(all_labels, all_preds)
prec = precision_score(all_labels, all_preds, average="binary", zero_division=0)
rec = recall_score(all_labels, all_preds, average="binary", zero_division=0)
f1 = f1_score(all_labels, all_preds, average="binary", zero_division=0)
cm = confusion_matrix(all_labels, all_preds)

print("\n📊 --- Final Model Performance ---")
print(f"Accuracy:  {acc*100:.2f}%")
print(f"Precision: {prec*100:.2f}%")
print(f"Recall:    {rec*100:.2f}%")
print(f"F1 Score:  {f1*100:.2f}%")
print("\nConfusion Matrix:")
print(cm)

# ---------------- Save Results ----------------
results = pd.DataFrame({
    "true_label": all_labels,
    "predicted_label": all_preds
})
results.to_csv(OUTPUT_PATH, index=False)
print(f"\n✅ Evaluation results saved to: {OUTPUT_PATH}")
