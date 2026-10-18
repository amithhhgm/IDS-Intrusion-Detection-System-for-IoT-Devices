"""XAI-IDS: CNN-LSTM Hybrid — Conv1D -> BiLSTM -> Self-Attention -> Softmax."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import logging
import time
from pathlib import Path
from typing import Tuple, Dict, Optional

from config import CNN_LSTM as CFG, MODEL_DIR, N_CLASSES, WINDOW_SIZE

logger = logging.getLogger(__name__)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SelfAttention(nn.Module):
    """Multi-head self-attention over LSTM time steps — in-model temporal attribution."""

    def __init__(self, hidden_dim: int, n_heads: int = 4):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads
        assert hidden_dim % n_heads == 0

        self.q = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.out = nn.Linear(hidden_dim, hidden_dim)
        self.weights: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, H = x.shape
        h = self.head_dim

        Q = self.q(x).view(B, T, self.n_heads, h).transpose(1, 2)
        K = self.k(x).view(B, T, self.n_heads, h).transpose(1, 2)
        V = self.v(x).view(B, T, self.n_heads, h).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / (h ** 0.5)
        attn = F.softmax(scores, dim=-1)
        self.weights = attn.detach().cpu()

        context = torch.matmul(attn, V)
        context = context.transpose(1, 2).contiguous().view(B, T, H)
        out = self.out(context)
        return out.mean(dim=1)


class CNNLSTM(nn.Module):
    """Conv1D (spatial) -> BiLSTM (temporal) -> Self-Attention -> Dense -> Softmax."""

    def __init__(
        self, n_features: int = 78, window_size: int = WINDOW_SIZE,
        conv1_filters: int = CFG["conv1_filters"], conv2_filters: int = CFG["conv2_filters"],
        kernel_size: int = CFG["kernel_size"], lstm_units: int = CFG["lstm_units"],
        attention_heads: int = CFG["attention_heads"], dense1_units: int = CFG["dense1_units"],
        dense2_units: int = CFG["dense2_units"], dropout_rate: float = CFG["dropout_rate"],
        num_classes: int = N_CLASSES,
    ):
        super().__init__()
        self.window_size = window_size

        self.conv1 = nn.Sequential(
            nn.Conv1d(n_features, conv1_filters, kernel_size, padding=kernel_size // 2),
            nn.ReLU(), nn.BatchNorm1d(conv1_filters),
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(conv1_filters, conv2_filters, kernel_size, padding=kernel_size // 2),
            nn.ReLU(), nn.BatchNorm1d(conv2_filters),
        )

        self.lstm = nn.LSTM(
            input_size=conv2_filters, hidden_size=lstm_units, num_layers=1,
            batch_first=True, bidirectional=True, dropout=0,
        )
        lstm_out_dim = lstm_units * 2
        self.attention = SelfAttention(lstm_out_dim, n_heads=attention_heads)

        self.classifier = nn.Sequential(
            nn.Linear(lstm_out_dim, dense1_units), nn.ReLU(), nn.Dropout(dropout_rate),
            nn.Linear(dense1_units, dense2_units), nn.ReLU(), nn.Dropout(dropout_rate / 2),
            nn.Linear(dense2_units, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1)
        x = self.conv1(x)
        x = self.conv2(x)
        x = x.permute(0, 2, 1)
        x, _ = self.lstm(x)
        x = self.attention(x)
        return self.classifier(x)

    def get_attention_weights(self) -> Optional[np.ndarray]:
        if self.attention.weights is not None:
            return self.attention.weights.mean(dim=1).numpy()
        return None


class CNNLSTMTrainer:
    """Training loop: class-weighted CE loss, Adam, early stopping, LR scheduling."""

    def __init__(self, model: CNNLSTM):
        self.model = model.to(DEVICE)
        self.history: Dict = {"train_loss": [], "val_loss": [], "val_f1": []}

    def train(
        self, X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
        epochs: int = CFG["epochs"], batch_size: int = CFG["batch_size"],
        lr: float = CFG["learning_rate"], patience: int = CFG["patience"],
    ) -> "CNNLSTMTrainer":
        class_counts = np.bincount(y_train, minlength=N_CLASSES).astype(float)
        class_counts = np.where(class_counts == 0, 1, class_counts)
        weights = torch.tensor(1.0 / class_counts, dtype=torch.float32).to(DEVICE)
        criterion = nn.CrossEntropyLoss(weight=weights)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

        train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
        val_ds   = TensorDataset(torch.tensor(X_val, dtype=torch.float32),   torch.tensor(y_val, dtype=torch.long))
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
        val_loader   = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False, num_workers=2)

        best_f1, no_improve = 0.0, 0
        best_path = MODEL_DIR / "cnn_lstm_best.pt"

        logger.info(f"Training CNN-LSTM on {DEVICE}, {len(train_ds):,} samples")

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            self.model.train()
            train_loss = 0.0
            for X_b, y_b in train_loader:
                X_b, y_b = X_b.to(DEVICE), y_b.to(DEVICE)
                optimizer.zero_grad()
                logits = self.model(X_b)
                loss = criterion(logits, y_b)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                train_loss += loss.item() * len(y_b)
            train_loss /= len(train_ds)

            val_loss, val_f1 = self._validate(val_loader, criterion)
            scheduler.step(val_f1)

            elapsed = time.time() - t0
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_f1"].append(val_f1)
            logger.info(f"Epoch {epoch:02d}/{epochs} | train_loss={train_loss:.4f} | "
                        f"val_loss={val_loss:.4f} | val_F1={val_f1:.4f} | {elapsed:.0f}s")

            if val_f1 > best_f1:
                best_f1, no_improve = val_f1, 0
                torch.save(self.model.state_dict(), best_path)
                logger.info(f"  New best F1={best_f1:.4f} saved")
            else:
                no_improve += 1
                if no_improve >= patience:
                    logger.info(f"Early stopping at epoch {epoch}")
                    break

        self.model.load_state_dict(torch.load(best_path, map_location=DEVICE))
        logger.info(f"Best model loaded (val_F1={best_f1:.4f})")
        return self

    def _validate(self, loader: DataLoader, criterion: nn.Module) -> Tuple[float, float]:
        from sklearn.metrics import f1_score as sk_f1
        self.model.eval()
        total_loss = 0.0
        all_preds, all_labels = [], []
        with torch.no_grad():
            for X_b, y_b in loader:
                X_b, y_b = X_b.to(DEVICE), y_b.to(DEVICE)
                logits = self.model(X_b)
                loss = criterion(logits, y_b)
                total_loss += loss.item() * len(y_b)
                all_preds.extend(logits.argmax(dim=1).cpu().numpy())
                all_labels.extend(y_b.cpu().numpy())
        val_loss = total_loss / len(loader.dataset)
        val_f1 = sk_f1(all_labels, all_preds, average="macro", zero_division=0)
        return val_loss, val_f1

    def predict(self, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
        self.model.eval()
        ds = TensorDataset(torch.tensor(X, dtype=torch.float32))
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
        preds = []
        with torch.no_grad():
            for (X_b,) in loader:
                logits = self.model(X_b.to(DEVICE))
                preds.append(logits.argmax(dim=1).cpu().numpy())
        return np.concatenate(preds)

    def predict_proba(self, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
        self.model.eval()
        ds = TensorDataset(torch.tensor(X, dtype=torch.float32))
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
        probas = []
        with torch.no_grad():
            for (X_b,) in loader:
                logits = self.model(X_b.to(DEVICE))
                probas.append(F.softmax(logits, dim=1).cpu().numpy())
        return np.concatenate(probas)

    def save(self, path: Optional[Path] = None):
        path = path or MODEL_DIR / "cnn_lstm_final.pt"
        torch.save({"model_state": self.model.state_dict(), "history": self.history, "config": CFG}, path)
        logger.info(f"CNN-LSTM saved to {path}")

    def load(self, path: Optional[Path] = None) -> "CNNLSTMTrainer":
        path = path or MODEL_DIR / "cnn_lstm_final.pt"
        ckpt = torch.load(path, map_location=DEVICE)
        self.model.load_state_dict(ckpt["model_state"])
        self.history = ckpt.get("history", {})
        logger.info(f"CNN-LSTM loaded from {path}")
        return self
