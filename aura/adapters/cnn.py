"""A small 1-D convolutional network on the raw window (EMG + IMU), in PyTorch.

Inputs are made amplitude-free per window: the high-passed EMG is divided by its overall RMS and the
log RMS of each channel enters separately, so the network can learn how much to trust absolute level,
which differs between people. Measured 0.482 macro F1 (``cnn-c7``), below LightGBM (DESIGN section 4).

Never import this module in a process that also imports LightGBM (OpenMP runtimes clash; segfault).

Contents:
    CnnConfig: Network and training settings.
    window_tensor: Network input of one window.
    GestureNet: Residual 1-D CNN with a log-RMS branch.
    CnnClassifier: The :class:`aura.application.ports.Classifier`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
import torch
from torch import nn

from aura.domain.errors import ConfigError, NotFittedError
from aura.domain.features import moving_average
from aura.domain.labels import N_CLASSES
from aura.domain.windows import EMG_CHANNELS, Window, WindowSet, resample

_EPS: Final[float] = 1e-6
_GYRO_SCALE: Final[float] = 100.0  # deg/s; brings the gyroscope near unit scale
_ACC_SCALE: Final[float] = 10.0  # centred accelerometer values are around 0.1 g
_N_EMG: Final[int] = len(EMG_CHANNELS)
_PREDICT_BATCH: Final[int] = 256


@dataclass
class CnnConfig:
    """Network and training settings.

    Attributes:
        length: Rows each window is resampled to.
        highpass_rows: Moving-average length subtracted from the EMG (as in the features).
        width: Channels of the first convolution; later blocks double it.
        epochs: Training epochs.
        batch_size: Mini-batch size.
        lr: AdamW learning rate (cosine schedule).
        weight_decay: AdamW weight decay.
        dropout: Dropout before the classifier.
        gain_jitter: Per-channel random gain range in training (0.2 = x0.8-1.2).
        channel_shift: Randomly rotate the eight EMG channels by up to this many places in training
            (an armband worn rotated); 0 turns it off.
        use_imu: Feed the six IMU channels.
        seed: Torch seed.
        device: ``"mps"``, ``"cuda"`` or ``"cpu"``; ``None`` picks the best available.
    """

    length: int = 256
    highpass_rows: int = 9
    width: int = 32
    epochs: int = 40
    batch_size: int = 64
    lr: float = 2e-3
    weight_decay: float = 1e-2
    dropout: float = 0.3
    gain_jitter: float = 0.2
    channel_shift: int = 0
    use_imu: bool = True
    seed: int = 0
    device: str | None = None

    def __post_init__(self) -> None:
        if self.length < 16 or self.width < 1 or self.epochs < 1 or self.batch_size < 2:
            raise ConfigError(f"invalid CNN sizes: {self}")
        if not 0 <= self.channel_shift < _N_EMG or not 0 <= self.gain_jitter < 1:
            raise ConfigError(f"channel_shift must be in [0, 8) and gain_jitter in [0, 1): {self}")


def window_tensor(window: Window, config: CnnConfig) -> tuple[np.ndarray, np.ndarray]:
    """Network input of one window.

    Returns:
        ``(channels, length)`` signal array and the ``(8,)`` log RMS of the EMG channels.
    """
    emg = window.emg - moving_average(window.emg, config.highpass_rows)
    rms = np.sqrt(np.mean(emg**2, axis=0)) + _EPS
    emg = emg / np.sqrt(np.mean(rms**2))
    parts = [emg]
    if config.use_imu:
        imu = window.imu.copy()
        imu[:, 3:] /= _GYRO_SCALE
        parts.append(imu * _ACC_SCALE)
    x = resample(np.concatenate(parts, axis=1), config.length).T
    return x.astype(np.float32), np.log(rms).astype(np.float32)


class _Block(nn.Module):
    """Two convolutions with batch norm and a (projected) residual connection."""

    def __init__(self, c_in: int, c_out: int, stride: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(c_in, c_out, 7, stride=stride, padding=3, bias=False),
            nn.BatchNorm1d(c_out),
            nn.GELU(),
            nn.Conv1d(c_out, c_out, 5, padding=2, bias=False),
            nn.BatchNorm1d(c_out),
        )
        self.skip = nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False) if (c_in != c_out or stride != 1) else None
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Residual block output."""
        return self.act(self.body(x) + (x if self.skip is None else self.skip(x)))


class GestureNet(nn.Module):
    """Residual 1-D CNN with mean+max pooling, plus a branch for the per-channel log RMS."""

    def __init__(self, in_channels: int, width: int, dropout: float) -> None:
        super().__init__()
        self.features = nn.Sequential(
            _Block(in_channels, width, 1),
            _Block(width, width * 2, 2),
            _Block(width * 2, width * 4, 2),
            _Block(width * 4, width * 4, 2),
        )
        self.level = nn.Sequential(nn.Linear(_N_EMG, 32), nn.GELU())
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width * 8 + 32, N_CLASSES))

    def forward(self, x: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
        """Logits ``(batch, 6)`` from signals ``(batch, channels, length)`` and log-RMS ``(batch, 8)``."""
        h = self.features(x)
        pooled = torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)
        lv = self.level(level - level.mean(dim=1, keepdim=True))
        return self.head(torch.cat([pooled, lv], dim=1))


def _device(name: str | None) -> torch.device:
    """The requested device, else CUDA, else MPS, else CPU."""
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class CnnClassifier:
    """:class:`aura.application.ports.Classifier` training :class:`GestureNet`."""

    def __init__(self, config: CnnConfig | None = None, name: str = "cnn") -> None:
        self.config = config or CnnConfig()
        self.name = name
        self.net: GestureNet | None = None
        self.device = _device(self.config.device)

    def __repr__(self) -> str:
        return f"CnnClassifier(name={self.name!r}, device={self.device}, fitted={self.net is not None})"

    def _arrays(self, windows: WindowSet) -> tuple[np.ndarray, np.ndarray]:
        """Stacked network inputs and log-RMS vectors of every window."""
        pairs = [window_tensor(w, self.config) for w in windows.windows]
        return np.stack([p[0] for p in pairs]), np.stack([p[1] for p in pairs])

    def _augment(self, x: torch.Tensor, level: torch.Tensor, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """Random per-channel gain and optional channel rotation (training only)."""
        cfg = self.config
        if cfg.gain_jitter > 0:
            gain = 1 + cfg.gain_jitter * (2 * torch.rand(x.shape[0], _N_EMG, 1, generator=gen) - 1)
            x = x.clone()
            x[:, :_N_EMG] = x[:, :_N_EMG] * gain.to(x.device)
            level = level + torch.log(gain.squeeze(2)).to(level.device)
        if cfg.channel_shift > 0:
            shift = int(torch.randint(-cfg.channel_shift, cfg.channel_shift + 1, (1,), generator=gen))
            if shift:
                x = x.clone()
                x[:, :_N_EMG] = torch.roll(x[:, :_N_EMG], shift, dims=1)
                level = torch.roll(level, shift, dims=1)
        return x, level

    def fit(self, train: WindowSet) -> None:
        """Train with class-balanced cross-entropy, AdamW and a one-cycle schedule.

        Raises:
            DataError: If ``train`` is unlabelled.
        """
        labels = train.require_labels()
        cfg = self.config
        torch.manual_seed(cfg.seed)
        gen = torch.Generator().manual_seed(cfg.seed)
        x_np, lv_np = self._arrays(train)
        x, lv = torch.from_numpy(x_np), torch.from_numpy(lv_np)
        y = torch.from_numpy(labels)
        counts = np.bincount(labels, minlength=N_CLASSES).astype(np.float32)
        weight = torch.tensor(len(y) / (N_CLASSES * np.maximum(counts, 1)), dtype=torch.float32)
        self.net = GestureNet(x.shape[1], cfg.width, cfg.dropout).to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        steps = cfg.epochs * int(np.ceil(len(y) / cfg.batch_size))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=steps, pct_start=0.1)
        loss_fn = nn.CrossEntropyLoss(weight=weight.to(self.device), label_smoothing=0.05)
        self.net.train()
        for _ in range(cfg.epochs):
            order = torch.randperm(len(y), generator=gen)
            for i in range(0, len(y), cfg.batch_size):
                idx = order[i : i + cfg.batch_size]
                if len(idx) < 2:
                    continue
                xb, lb = self._augment(x[idx], lv[idx], gen)
                logits = self.net(xb.to(self.device), lb.to(self.device))
                loss = loss_fn(logits, y[idx].to(self.device))
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()

    @torch.no_grad()
    def predict_proba(self, windows: WindowSet) -> np.ndarray:
        """Softmax probabilities, ``(n, 6)``.

        Raises:
            NotFittedError: If called before :meth:`fit`.
        """
        if self.net is None:
            raise NotFittedError(f"{self.name}: call fit() before predict_proba()")
        self.net.eval()
        x_np, lv_np = self._arrays(windows)
        out = []
        for i in range(0, len(x_np), _PREDICT_BATCH):
            xb = torch.from_numpy(x_np[i : i + _PREDICT_BATCH]).to(self.device)
            lb = torch.from_numpy(lv_np[i : i + _PREDICT_BATCH]).to(self.device)
            out.append(torch.softmax(self.net(xb, lb), dim=1).cpu().numpy())
        return np.concatenate(out)
