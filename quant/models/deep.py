"""
Quant Models Deep — 深度学习模型
=================================
基于 PyTorch 的深度学习模型 (可选扩展)。

支持的模型:
    - TabNet: 表格数据的注意力网络
    - Transformer Encoder: 因子交叉交互
    - LSTM + Attention: 时间序列特征提取

注意:
    这些模型依赖 PyTorch，作为可选增强。默认使用 LightGBM 集成。
    仅在 GPU 可用或显式配置时启用。

用法:
    from quant.models.deep import TabNetModel, TransformerModel
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np

from quant.core.logging import get_logger

logger = get_logger(__name__)
warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════
#  PyTorch 检查
# ═══════════════════════════════════════════════════════════════

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    HAS_TORCH = True
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"PyTorch 可用 (device={DEVICE})")
except ImportError:
    HAS_TORCH = False
    DEVICE = "cpu"
    logger.info("PyTorch 未安装，深度学习模型不可用")


# ═══════════════════════════════════════════════════════════════
#  Transformer Encoder Model
# ═══════════════════════════════════════════════════════════════

if HAS_TORCH:

    class FactorTransformer(nn.Module):
        """因子 Transformer — 捕获因子间交叉交互。

        架构:
            - 输入: (batch, n_features) → embedding → (batch, n_features, d_model)
            - Multi-head Self-Attention (2 layers)
            - Global Average Pooling
            - MLP head → scalar prediction
        """

        def __init__(
            self,
            n_features: int,
            d_model: int = 64,
            n_heads: int = 4,
            n_layers: int = 2,
            dropout: float = 0.1,
        ):
            super().__init__()
            self.feature_embedding = nn.Linear(1, d_model)
            self.pos_encoding = nn.Parameter(torch.randn(1, n_features, d_model) * 0.02)

            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=n_heads,
                dim_feedforward=d_model * 4, dropout=dropout,
                batch_first=True,
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

            self.mlp = nn.Sequential(
                nn.Linear(d_model, d_model * 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * 2, 1),
            )

        def forward(self, x):
            # x: (batch, n_features)
            batch_size = x.shape[0]
            # (batch, n_features) → (batch, n_features, 1) → embed
            x = x.unsqueeze(-1)  # (B, F, 1)
            x = self.feature_embedding(x)  # (B, F, d_model)
            x = x + self.pos_encoding[:, :x.shape[1], :]

            x = self.transformer(x)  # (B, F, d_model)
            x = x.mean(dim=1)  # Global average pooling
            return self.mlp(x).squeeze(-1)


    class FactorLSTM(nn.Module):
        """LSTM + Attention — 时间序列因子模型。

        用于时间序列因子数据 (batch, seq_len, n_features)。
        """

        def __init__(
            self,
            n_features: int,
            hidden_size: int = 128,
            n_layers: int = 2,
            dropout: float = 0.2,
        ):
            super().__init__()
            self.lstm = nn.LSTM(
                n_features, hidden_size, n_layers,
                batch_first=True, dropout=dropout, bidirectional=True,
            )
            self.attention = nn.Linear(hidden_size * 2, 1)
            self.mlp = nn.Sequential(
                nn.Linear(hidden_size * 2, hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size, 1),
            )

        def forward(self, x):
            # x: (batch, seq_len, n_features)
            lstm_out, _ = self.lstm(x)  # (B, S, 2H)

            # Attention pooling
            attn_weights = torch.softmax(self.attention(lstm_out), dim=1)
            context = (attn_weights * lstm_out).sum(dim=1)

            return self.mlp(context).squeeze(-1)


# ═══════════════════════════════════════════════════════════════
#  训练器包装
# ═══════════════════════════════════════════════════════════════

class DeepModelTrainer:
    """深度学习模型训练器 (PyTorch)。

    Example:
        if HAS_TORCH:
            model = FactorTransformer(n_features=X.shape[1])
            trainer = DeepModelTrainer(model)
            trainer.fit(X_train, y_train, X_val, y_val)
    """

    def __init__(
        self,
        model: nn.Module,
        device: str = DEVICE,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
    ):
        if not HAS_TORCH:
            raise ImportError("PyTorch 未安装")

        self.model = model.to(device)
        self.device = device
        self.optimizer = optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.criterion = nn.HuberLoss()  # Robust to outliers
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", patience=10, factor=0.5
        )
        self.best_loss = float("inf")
        self.best_state = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        batch_size: int = 128,
        epochs: int = 100,
        patience: int = 20,
        verbose: bool = False,
    ) -> dict:
        """训练模型。"""
        # 转为 tensor
        X_tr = torch.FloatTensor(X_train).to(self.device)
        y_tr = torch.FloatTensor(y_train).to(self.device)

        # 如果是 Transformer (2D input) 需要特殊处理
        if isinstance(self.model, FactorTransformer):
            pass  # 2D input
        elif isinstance(self.model, FactorLSTM):
            # 3D input: (batch, 1, features)
            X_tr = X_tr.unsqueeze(1)

        dataset = TensorDataset(X_tr, y_tr)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        if X_val is not None and y_val is not None:
            X_v = torch.FloatTensor(X_val).to(self.device)
            y_v = torch.FloatTensor(y_val).to(self.device)
            if isinstance(self.model, FactorLSTM):
                X_v = X_v.unsqueeze(1)
        else:
            X_v, y_v = None, None

        history = {"train_loss": [], "val_loss": []}
        patience_counter = 0
        self.best_state = None

        for epoch in range(epochs):
            # Training
            self.model.train()
            train_loss = 0.0
            for Xb, yb in loader:
                self.optimizer.zero_grad()
                pred = self.model(Xb)
                loss = self.criterion(pred, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                train_loss += loss.item() * len(Xb)
            train_loss /= len(y_tr)
            history["train_loss"].append(train_loss)

            # Validation
            val_loss = None
            if X_v is not None:
                self.model.eval()
                with torch.no_grad():
                    pred = self.model(X_v)
                    val_loss = self.criterion(pred, y_v).item()
                history["val_loss"].append(val_loss)
                self.scheduler.step(val_loss)
            else:
                self.scheduler.step(train_loss)

            # Early stopping
            current_loss = val_loss if val_loss is not None else train_loss
            if current_loss < self.best_loss - 1e-6:
                self.best_loss = current_loss
                self.best_state = {
                    k: v.cpu().clone() for k, v in self.model.state_dict().items()
                }
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= patience:
                if verbose:
                    logger.info(f"Early stopping at epoch {epoch+1}")
                break

            if verbose and epoch % 10 == 0:
                msg = f"Epoch {epoch+1}/{epochs}: loss={train_loss:.4f}"
                if val_loss is not None:
                    msg += f", val_loss={val_loss:.4f}"
                logger.debug(msg)

        # Restore best
        if self.best_state is not None:
            self.model.load_state_dict(self.best_state)

        return history

    def predict(self, X: np.ndarray) -> np.ndarray:
        """预测。"""
        self.model.eval()
        X_t = torch.FloatTensor(X).to(self.device)
        if isinstance(self.model, FactorLSTM):
            X_t = X_t.unsqueeze(1)
        with torch.no_grad():
            return self.model(X_t).cpu().numpy()


def create_transformer_model(
    n_features: int,
    d_model: int = 64,
    n_heads: int = 4,
    **kwargs,
) -> "FactorTransformer":
    """创建因子 Transformer 模型。"""
    if not HAS_TORCH:
        raise ImportError("PyTorch 未安装")
    return FactorTransformer(
        n_features=n_features, d_model=d_model, n_heads=n_heads, **kwargs
    )


def create_lstm_model(
    n_features: int,
    hidden_size: int = 128,
    **kwargs,
) -> "FactorLSTM":
    """创建 LSTM+Attention 模型。"""
    if not HAS_TORCH:
        raise ImportError("PyTorch 未安装")
    return FactorLSTM(n_features=n_features, hidden_size=hidden_size, **kwargs)
