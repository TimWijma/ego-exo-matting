"""Full-frame alpha errors. Lower is better for every metric.

Grad/Conn follow the definitions used by RVM's evaluate_lr.py, including
per-image min/max normalization for Grad, replicate borders and 4-connectivity.
Implementation is independent; see docs/matting.md for definitions/provenance.
"""

from dataclasses import asdict, dataclass

import cv2
import numpy as np

from .base import validate_alpha


@dataclass(frozen=True)
class MattingMetricConfig:
    sad_scale: float
    mse_scale: float
    grad_scale: float
    conn_scale: float
    gradient_sigma: float
    gradient_epsilon: float
    connectivity_step: float
    connectivity_phi_threshold: float

    def __post_init__(self):
        for name, value in asdict(self).items():
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"Metric parameter {name} must be finite and positive.")
        n = 1 / self.connectivity_step
        if self.connectivity_step > 1 or not np.isclose(n, round(n)):
            raise ValueError("Connectivity step must divide 1 exactly.")
        if self.connectivity_phi_threshold > 1:
            raise ValueError("Connectivity phi threshold must be <= 1.")
        if np.sqrt(2 * np.pi) * self.gradient_sigma * self.gradient_epsilon >= 1:
            raise ValueError("Gradient epsilon is too large for this sigma.")


class MattingMetrics:
    def __init__(self, config: MattingMetricConfig):
        self.config = config
        sigma, epsilon = config.gradient_sigma, config.gradient_epsilon
        radius = int(np.ceil(sigma * np.sqrt(-2 * np.log(np.sqrt(2 * np.pi) * sigma * epsilon))))
        y, x = np.mgrid[-radius : radius + 1, -radius : radius + 1]
        kernel = -x * np.exp(-(x * x + y * y) / (2 * sigma * sigma))
        self.dx = kernel / np.linalg.norm(kernel)
        self.dy = self.dx.T

    def _gradient(self, alpha: np.ndarray) -> np.ndarray:
        normalized = cv2.normalize(alpha, None, 1.0, 0.0, cv2.NORM_MINMAX)
        dx = cv2.filter2D(normalized, -1, self.dx, borderType=cv2.BORDER_REPLICATE)
        dy = cv2.filter2D(normalized, -1, self.dy, borderType=cv2.BORDER_REPLICATE)
        return np.sqrt(dx * dx + dy * dy)

    def _connectivity(self, prediction: np.ndarray, reference: np.ndarray) -> float:
        config = self.config
        levels = np.linspace(0, 1, round(1 / config.connectivity_step) + 1)
        disconnected_at = np.full(reference.shape, -1.0, dtype=np.float64)
        for lower, upper in zip(levels, levels[1:]):
            intersection = ((prediction >= upper) & (reference >= upper)).astype(np.uint8)
            count, labels, stats, _ = cv2.connectedComponentsWithStats(intersection, connectivity=4)
            largest = np.zeros(reference.shape, bool)
            if count > 1:
                largest = labels == (1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            disconnected_at[(disconnected_at == -1) & ~largest] = lower
        disconnected_at[disconnected_at == -1] = 1
        p, r = prediction - disconnected_at, reference - disconnected_at
        p_phi = 1 - p * (p >= config.connectivity_phi_threshold)
        r_phi = 1 - r * (r >= config.connectivity_phi_threshold)
        return float(np.abs(p_phi - r_phi).sum())

    def __call__(self, prediction: np.ndarray, reference: np.ndarray) -> dict[str, float]:
        prediction = validate_alpha(prediction, reference.shape)
        reference = validate_alpha(reference, reference.shape)
        difference = prediction.astype(np.float64) - reference.astype(np.float64)
        gradient_difference = self._gradient(prediction) - self._gradient(reference)
        config = self.config
        return {
            "sad": float(np.abs(difference).sum() * config.sad_scale),
            "mse": float(np.square(difference).mean() * config.mse_scale),
            "grad": float(
                np.square(gradient_difference.astype(np.float64)).sum() * config.grad_scale
            ),
            "conn": self._connectivity(prediction, reference) * config.conn_scale,
        }
