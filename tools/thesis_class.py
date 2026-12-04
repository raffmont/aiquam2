"""Particle-only representations and compact classifiers inspired by the thesis."""

from itertools import pairwise

import numpy as np
from scipy.ndimage import uniform_filter1d
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import pairwise_distances


def band_series(temporal):
    counts, observed, wet = np.split(temporal, 3, axis=1)
    counts = np.expm1(counts)
    boundaries = (0, 5, 10, 20, 35, 50)
    totals, coverage, seabed = [], [], []
    for lo, hi in pairwise(boundaries):
        totals.append(np.log1p(counts[:, lo:hi].sum(axis=1)))
        coverage.append(observed[:, lo:hi].mean(axis=1))
        seabed.append(wet[:, lo:hi].mean(axis=1))
    return np.stack(totals, axis=1), np.stack(coverage, axis=1), np.stack(seabed, axis=1)


class ParticleProjection(TransformerMixin, BaseEstimator):
    def __init__(self, mode):
        self.mode = mode

    def fit(self, x, y=None):
        return self

    def transform(self, x):
        counts, observed, wet = band_series(x)
        if self.mode == 'water_column':
            column = np.log1p(np.expm1(counts).sum(axis=1))
            return np.concatenate([column, observed.mean(axis=1)], axis=1)
        if self.mode == 'column_coverage':
            return observed.mean(axis=1)
        if self.mode == 'mask_only':
            return np.concatenate([observed.reshape(len(x), -1), wet[:, :, 0]], axis=1)
        if self.mode == 'trend_residual':
            trend = uniform_filter1d(counts, size=9, axis=-1, mode='nearest')
            # Keep lag information and distinguish smooth exposure from short pulses.
            channels = np.concatenate([trend, counts - trend, observed], axis=1)
            return np.concatenate([channels.reshape(len(x), -1), wet[:, :, 0]], axis=1)
        if self.mode == 'exposure_windows':
            totals = np.expm1(counts).sum(axis=1)
            known = observed.any(axis=1)
            features = []
            for duration in (6, 12, 24, 48, 71):
                count = known[:, -duration:].sum(axis=1)
                mean = np.divide(totals[:, -duration:].sum(axis=1), count,
                                 out=np.zeros(len(x)), where=count > 0)
                features.append(np.log1p(mean))
            return np.column_stack(features)
        if self.mode == 'cnn':
            return np.concatenate([counts, observed, wet], axis=1).astype(np.float32)
        raise ValueError(f'Unknown particle projection: {self.mode}')


class SamplingDayKNN(BaseEstimator):
    """Vote using at most one neighbour from each historical sampling day."""

    def __init__(self, k=5):
        self.k = k

    def fit(self, x, y, days):
        self.x_ = x
        self.days_ = days
        self.classes_, self.y_ = np.unique(y, return_inverse=True)
        return self

    def predict_proba(self, x):
        result = np.zeros((len(x), len(self.classes_)))
        for row, distances in enumerate(pairwise_distances(x, self.x_)):
            days = set()
            for index in np.argsort(distances, kind='stable'):
                day = self.days_[index]
                if day in days:
                    continue
                days.add(day)
                result[row, self.y_[index]] += 1
                if len(days) == self.k:
                    break
            result[row] /= len(days)
        return result


class CompactCNN(BaseEstimator):
    """Small CPU temporal CNN with the same class weights for both loss variants."""

    def __init__(self, gamma=0., epochs=25, seed=42):
        self.gamma = gamma
        self.epochs = epochs
        self.seed = seed

    @staticmethod
    def network(channels, classes):
        from torch import nn

        return nn.Sequential(
            nn.Conv1d(channels, 16, kernel_size=5, padding=2), nn.ReLU(),
            nn.AvgPool1d(2),
            nn.Conv1d(16, 24, kernel_size=5, padding=2), nn.ReLU(),
            nn.AdaptiveAvgPool1d(5), nn.Flatten(), nn.Dropout(.2),
            nn.Linear(24 * 5, classes),
        )

    def fit(self, x, y):
        import torch
        from torch.nn import functional

        torch.manual_seed(self.seed)
        torch.set_num_threads(2)
        self.classes_, target, counts = np.unique(y, return_inverse=True, return_counts=True)
        weights = 1 / np.sqrt(counts)
        weights = torch.as_tensor(weights / weights.mean(), dtype=torch.float32)
        self.center_ = x.mean(axis=(0, 2), keepdims=True)
        self.scale_ = x.std(axis=(0, 2), keepdims=True).clip(min=.1)
        x = torch.from_numpy((x - self.center_) / self.scale_)
        target = torch.as_tensor(target, dtype=torch.long)
        self.model_ = self.network(x.shape[1], len(self.classes_))
        optimizer = torch.optim.AdamW(self.model_.parameters(), lr=.001, weight_decay=.01)
        generator = torch.Generator().manual_seed(self.seed)
        self.model_.train()
        for _ in range(self.epochs):
            for batch in torch.randperm(len(x), generator=generator).split(32):
                optimizer.zero_grad()
                logits = self.model_(x[batch])
                ce = functional.cross_entropy(logits, target[batch], reduction='none')
                loss = (weights[target[batch]] * (-torch.expm1(-ce)).pow(self.gamma) * ce).mean()
                loss.backward()
                optimizer.step()
        return self

    def predict_proba(self, x):
        import torch

        self.model_.eval()
        with torch.no_grad():
            logits = self.model_(torch.from_numpy((x - self.center_) / self.scale_))
            return torch.softmax(logits, dim=1).numpy()
