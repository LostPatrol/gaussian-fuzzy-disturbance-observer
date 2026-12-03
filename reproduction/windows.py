"""Choose two adjacent plant averages from available times using their exact curvature/noise bound."""

from dataclasses import dataclass

import numpy as np

from channel import quadrature


@dataclass
class Window:
    """Store one causal three-reading derivative formula and its two error factors."""

    middle: int
    first: int
    weights: np.ndarray
    bias_factor: float
    noise_factor: float

    def bound(self, noise, curvature):
        """Combine the declared deterministic noise and curvature budgets."""
        return noise*self.noise_factor + curvature*self.bias_factor

    def estimate(self, samples):
        """Apply weights in terminal, middle, earliest order, including the known zero state."""
        return self.weights @ samples[[-1, self.middle, self.first]]


def age_moments(length, pole):
    """Compute the plant mass and the first two normalized backward-age moments."""
    if pole == 0:
        return length, length/2, length**2/3
    exponent = pole*length
    mass = -np.expm1(-exponent)/pole
    if exponent > 1:
        # Integration by parts avoids resolving a narrow exponential boundary layer.
        edge = length*np.exp(-exponent)/mass
        mean = (1-edge)/pole
        return mass, mean, (2*mean-length*edge)/pole
    nodes, weights = quadrature(32)  # Smooth short-cell formulas avoid subtractive cancellation.
    ages = length*(nodes+1)/2
    density_weights = weights*np.exp(-pole*ages)*length/(2*mass)
    return mass, density_weights @ ages, density_weights @ ages**2


def available_windows(times, pole, noise_weights):
    """Enumerate ordered triples ending at the last reading; the first noise weight may be zero."""
    times = np.asarray(times)
    noise_weights = np.asarray(noise_weights)
    windows = []
    for middle in range(1, len(times)-1):
        h = times[-1]-times[middle]
        mass_h, mean_h, second_h = age_moments(h, pole)
        for first in range(middle):
            k = times[middle]-times[first]
            mass_k, mean_k, second_k = age_moments(k, pole)
            separation = h+mean_k-mean_h  # Distance between the two weighted centroids.
            weights = np.array([1/mass_h, -np.exp(-pole*h)/mass_h-1/mass_k,
                                np.exp(-pole*k)/mass_k])/separation
            bias = (h*h+2*h*mean_k+second_k-second_h)/(2*separation)
            noise = abs(weights) @ noise_weights[[-1, middle, first]]
            windows.append(Window(middle, first, weights, bias, noise))
    return windows
