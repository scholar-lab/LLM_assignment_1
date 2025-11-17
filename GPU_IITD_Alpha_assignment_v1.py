# -*- coding: utf-8 -*-
"""
Created on Fri Oct 24 16:02:06 2025

@author: scholar
"""

# -*- coding: utf-8 -*-
"""
Refined Decoder-Only Transformer Implementation for TinyStories Dataset
Author: umaka
Date: Oct 22, 2025
Assignment: AIL861 / ELL8299 / ELL881 - Advanced LLMs
"""

###########################################################################
# Imports
###########################################################################
import os
import re
import math
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt
from datasets import load_dataset, load_from_disk
from collections import Counter
from torch.utils.data import Dataset, DataLoader
import wandb

###########################################################################
# Reproducibility
###########################################################################
seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False

###########################################################################
# Device Setup
###########################################################################
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("Running on CPU.")

###########################################################################
# Step 1: Load TinyStories dataset (train + validation splits)
###########################################################################
dataset_path = "tiny_stories_local"

if not os.path.exists(dataset_path):
    ds = load_dataset("roneneldan/TinyStories")
    ds.save_to_disk(dataset_path)
else:
    ds = load_from_disk(dataset_path)

print("1. TinyStories dataset loaded successfully.")
print(ds)

###########################################################################
# Step 2: Simple Word-Level Tokenization
###########################################################################
def simple_tokenize(example):
    tokens = re.findall(r"\b\w+\b", example["text"].lower())
    return {"tokens": tokens}

tokenized_ds = ds.map(simple_tokenize)
print("2. Tokenization complete.")

tokenized_path = "IITD_tiny_stories_tokenized"
tokenized_ds.save_to_disk(tokenized_path)

###########################################################################
# Step 3: Build Vocabulary
###########################################################################
print("3. Building vocabulary...")

word_counter = Counter()
for split in tokenized_ds.keys():
    for example in tokenized_ds[split]:
        word_counter.update(example["tokens"])

special_tokens = ["<pad>", "<unk>", "<sos>", "<eos>"]
word2idx = {tok: i for i, tok in enumerate(special_tokens)}

max_vocab_size = 25000
for word, _ in word_counter.most_common(max_vocab_size):
    if word not in word2idx:
        word2idx[word] = len(word2idx)

vocab_size = len(word2idx)
idx2word = {v: k for k, v in word2idx.items()}
print(f"3.1 Vocabulary size: {vocab_size}")

vocab_file = "IITD_tiny_stories_vocab.json"
with open(vocab_file, "w", encoding="utf-8") as f:
    json.dump(word2idx, f, ensure_ascii=False, indent=2)
print(f"3.2 Vocabulary saved to {vocab_file}")

###########################################################################
# Step 4: Initialize Embedding Matrix from FastText
###########################################################################
embedding_dim = 300
embedding_matrix = np.zeros((vocab_size, embedding_dim), dtype=np.float32)

fasttext_path = "wiki-news-300d-1M.vec"
found = 0
print("4. Loading FastText vectors (may take a while)...")

with open(fasttext_path, "r", encoding="utf-8", errors="ignore") as f:
    header = f.readline()
    for line in f:
        parts = line.rstrip().split(" ")
        if len(parts) <= 2:
            continue
        word = parts[0]
        if word in word2idx:
            vec = np.array(parts[1:], dtype=np.float32)
            embedding_matrix[word2idx[word]] = vec
            found += 1

rng = np.random.default_rng(seed)
for w, i in word2idx.items():
    if not np.any(embedding_matrix[i]):
        if w == "<pad>":
            embedding_matrix[i] = np.zeros(embedding_dim)
        else:
            embedding_matrix[i] = rng.normal(scale=0.6, size=(embedding_dim,))

print(f"4.1 Found pretrained embeddings for {found}/{vocab_size} tokens ({found/vocab_size:.2%})")
np.save("IITD_tiny_stories_embedding_matrix.npy", embedding_matrix)
print("4.2 Embedding matrix saved.")

###########################################################################
# Step 5: Define Model Components
###########################################################################
class CustomLayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(normalized_shape))
        self.beta = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, unbiased=False, keepdim=True)
        x_hat = (x - mean) / torch.sqrt(var + self.eps)
        return self.gamma * x_hat + self.beta


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads, max_len=5000):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_head = d_model // num_heads
        self.num_heads = num_heads
        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)
        self.register_buffer("causal_mask", torch.tril(torch.ones(max_len, max_len)).unsqueeze(0).unsqueeze(0))

    def forward(self, x):
        B, T, C = x.shape
        q = self.q_linear(x).view(B, T, self.num_heads, self.d_head).transpose(1, 2)
        k = self.k_linear(x).view(B, T, self.num_heads, self.d_head).transpose(1, 2)
        v = self.v_linear(x).view(B, T, self.num_heads, self.d_head).transpose(1, 2)
        attn_scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        mask = self.causal_mask[:, :, :T, :T]
        attn_scores = attn_scores.masked_fill(mask == 0, float("-inf"))
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_output = attn_weights @ v
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, C)
        return self.out(attn_output)


class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, dim_feedforward, dropout=0.1):
        super().__init__()
        self.ln1 = CustomLayerNorm(d_model)
        self.ln2 = CustomLayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, num_heads)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(),
            nn.Linear(dim_feedforward, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.dropout(self.attn(self.ln1(x)))
        x = x + self.dropout(self.ff(self.ln2(x)))
        return x


class TransformerLM(nn.Module):
    def __init__(self, vocab_size, d_model=300, num_heads=10, num_layers=3, dim_feedforward=1200, max_len=64):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len)
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, num_heads, dim_feedforward)
            for _ in range(num_layers)
        ])
        self.ln_f = CustomLayerNorm(d_model)
        self.fc_out = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        x = self.token_embedding(x)
        x = self.pos_encoding(x)
        for layer in self.layers:
            x = layer(x)
        x = self.ln_f(x)
        logits = self.fc_out(x)
        return logits

###########################################################################
# Step 6: Dataset Class
###########################################################################
class TinyStoriesDataset(Dataset):
    def __init__(self, examples, word2idx, context_length=64):
        self.context_length = context_length
        self.word2idx = word2idx
        self.tokens = []
        for ex in examples:
            toks = [word2idx.get(t, word2idx["<unk>"]) for t in ex["tokens"]]
            self.tokens.extend([word2idx["<sos>"]] + toks + [word2idx["<eos>"]])

    def __len__(self):
        return len(self.tokens) - self.context_length

    def __getitem__(self, idx):
        x = torch.tensor(self.tokens[idx:idx+self.context_length], dtype=torch.long)
        y = torch.tensor(self.tokens[idx+1:idx+self.context_length+1], dtype=torch.long)
        return x, y

###########################################################################
# Step 7: Training Configuration
###########################################################################
# Set custom folder
os.environ["WANDB_DIR"] = "wandb_logs"
wandb.init(project="tinystories_transformer")

embedding_matrix = torch.tensor(embedding_matrix, dtype=torch.float32).to(device)
vocab_size = len(word2idx)
d_model = embedding_matrix.shape[1]
context_length = 64
batch_size = 1024 
epochs = 1 

train_dataset = TinyStoriesDataset(tokenized_ds["train"], word2idx, context_length)
val_dataset = TinyStoriesDataset(tokenized_ds["validation"], word2idx, context_length)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

model = TransformerLM(vocab_size, d_model=d_model, num_heads=10, num_layers=3, dim_feedforward=4*d_model, max_len=context_length).to(device)
model.token_embedding.weight.data.copy_(embedding_matrix)

pad_idx = word2idx.get("<pad>", 0)
criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
optimizer = optim.Adam(model.parameters(), lr=3e-4)

###########################################################################
# Step 8: Training Loop with GPU Monitoring
###########################################################################
train_losses, val_losses, perplexities = [], [], []

for epoch in range(epochs):
    model.train()
    total_loss = 0
    for i, (x_batch, y_batch) in enumerate(train_loader):
        x_batch, y_batch = x_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        logits = model(x_batch)
        loss = criterion(logits.view(-1, logits.size(-1)), y_batch.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()

        if (i + 1) % 100 == 0 or (i + 1) == len(train_loader):
            avg_loss = total_loss / (i + 1)
            gpu_mem = torch.cuda.memory_allocated() / 1e6 if torch.cuda.is_available() else 0
            print(f"Epoch [{epoch+1}/{epochs}] Batch [{i+1}/{len(train_loader)}] "
                  f"Loss: {avg_loss:.4f} | GPU Memory: {gpu_mem:.2f} MB", end="\r")

    avg_train_loss = total_loss / len(train_loader)
    train_losses.append(avg_train_loss)
    perplexities.append(math.exp(avg_train_loss))

    model.eval()
    val_loss = 0
    with torch.no_grad():
        for x_val, y_val in val_loader:
            x_val, y_val = x_val.to(device), y_val.to(device)
            logits = model(x_val)
            loss = criterion(logits.view(-1, logits.size(-1)), y_val.view(-1))
            val_loss += loss.item()
    avg_val_loss = val_loss / len(val_loader)
    val_losses.append(avg_val_loss)

    wandb.log({
        "epoch": epoch + 1,
        "train_loss": avg_train_loss,
        "val_loss": avg_val_loss,
        "perplexity": math.exp(avg_train_loss)
    })

    print(f"\nEpoch {epoch+1}/{epochs} | Train Loss: {avg_train_loss:.4f} | "
          f"Val Loss: {avg_val_loss:.4f} | Perplexity: {math.exp(avg_train_loss):.2f}")

torch.save(model.state_dict(), "IITD_transformer_tinystories.pt")
print("5. Model saved as 'transformer_tinystories.pt'")

###########################################################################
# Step 9: Plot Curves
###########################################################################
plt.figure(figsize=(10,5))
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training & Validation Loss")
plt.legend()
#plt.show()
plt.savefig("TrainingValidation.png", dpi=300)
plt.close()


plt.figure(figsize=(10,5))
plt.plot(perplexities, label="Perplexity")
plt.xlabel("Epoch")
plt.ylabel("Perplexity")
plt.title("Perplexity Curve")
plt.legend()
#plt.show()
plt.savefig("Perplexity.png", dpi=300)
plt.close()
