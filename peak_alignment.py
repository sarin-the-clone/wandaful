# peak_alignment.py
# Description: Reference-guided peak alignment, recreated because the original code was lost. The manuscript's Methods describe
#              the original incompletely, so this is not a faithful copy: the author chose this version as the closest to the original
#              by its effect on the spectra. Window, sigma, fade_start, rel_prominence and min_reference_level are choices made for this recreation.
#              Steps: reference peaks from pure-compound spectra; a detection window around each reference; the most prominent local
#              peak in each window gives that reference's shift, with less influence the closer it lies to the window edge; Gaussian-weighted
#              interpolation of the shifts gives a smooth shift field that fades away from the references; the field aligns the spectrum.
#              The author recalls that the original took each reference from the averaged pure-compound profiles. That gives positions
#              within 15 mV of the medians used here (DCF 0.410, UA 0.260, AA 0.250 V from 25 µM or more), so this was not changed.
#              Alignment is not used in the manuscript.

import numpy as np
from scipy.io import loadmat
from scipy.signal import find_peaks
from sklearn.base import BaseEstimator, TransformerMixin

FIRST_CHANNEL = 5


def load_potentials(path="./DatasetWanda.mat"):
    """Potential axis in volts for the channels kept by shared.load_spectra."""
    data = loadmat(path)
    return np.ravel(data["Xtr"][0, 0]["axisscale"][1, 0])[FIRST_CHANNEL:].astype(float)


def local_peaks(spectrum, rel_prominence):
    """Local maxima and their prominences; the threshold is relative because signal size varies widely between spectra."""
    index, properties = find_peaks(spectrum, prominence=rel_prominence * (spectrum.max() - spectrum.min()))
    return index, properties["prominences"]


class PeakAligner(BaseEstimator, TransformerMixin):
    """Fit uses pure-compound spectra from the data it is given, so references never come from a test set."""
    def __init__(self, potentials, window=0.10, sigma=0.10, rel_prominence=0.05, min_reference_level=25.0, fade_start=0.04):
        self.potentials = potentials
        self.window = window
        self.sigma = sigma
        self.rel_prominence = rel_prominence
        self.min_reference_level = min_reference_level
        self.fade_start = fade_start
    def fit(self, X, Y):
        X, Y, v = np.asarray(X, dtype=float), np.asarray(Y, dtype=float), np.asarray(self.potentials, dtype=float)
        pure = np.sum(Y > 0, axis=1) == 1
        references = []
        for k in range(Y.shape[1]):
            rows = np.flatnonzero(pure & (Y[:, k] > 0))
            strong = rows[Y[rows, k] >= self.min_reference_level]
            positions = []
            for i in (strong if strong.size else rows):
                index, prominences = local_peaks(X[i], self.rel_prominence)
                if index.size:
                    positions.append(v[index[np.argmax(prominences)]])
            if positions:
                references.append(float(np.median(positions)))
        self.references_ = np.asarray(references)
        return self
    def peak_shifts(self, spectrum):
        """Shift of the matched local peak per reference, in volts; NaN where the window holds no peak."""
        v = np.asarray(self.potentials, dtype=float)
        index, prominences = local_peaks(spectrum, self.rel_prominence)
        shifts = np.full(self.references_.shape, np.nan)
        for k, reference in enumerate(self.references_):
            inside = np.abs(v[index] - reference) <= self.window
            if inside.any():
                shifts[k] = v[index[inside][np.argmax(prominences[inside])]] - reference
        return shifts
    def influence(self, shifts):
        """Full up to fade_start from the reference, then falling smoothly to none at the window edge, so that nearly equal peaks get nearly equal shifts."""
        position = np.clip((np.abs(shifts) - self.fade_start) / (self.window - self.fade_start), 0.0, 1.0)
        return np.cos(0.5 * np.pi * position) ** 2
    def shift_field(self, spectrum):
        """Gaussian-weighted interpolation of the matched shifts, fading smoothly to zero outside every reference's region of influence.
        The width keeps the field gentle enough that a shift anywhere inside the window cannot fold the signal over itself."""
        v = np.asarray(self.potentials, dtype=float)
        shifts = self.peak_shifts(spectrum)
        matched = np.isfinite(shifts)
        if not matched.any():
            return np.zeros_like(v)
        weights = self.influence(shifts[matched]) * np.exp(-0.5 * ((v[:, None] - self.references_[matched]) / self.sigma) ** 2)
        return (weights * shifts[matched]).sum(axis=1) / np.maximum(weights.sum(axis=1), 1e-12) * (1 - np.prod(1 - weights, axis=1))
    def transform(self, X):
        X, v = np.asarray(X, dtype=float), np.asarray(self.potentials, dtype=float)
        aligned = np.zeros_like(X)
        for i, spectrum in enumerate(X):
            aligned[i] = np.interp(v + self.shift_field(spectrum), v, spectrum)
        return aligned.astype(np.float32)
