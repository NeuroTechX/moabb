"""Classifiers for cross-system transfer learning.

A *system* is an acquisition setup: an EEG device with its own montage and
sampling rate. The systems in a cross-system benchmark do not necessarily
share the same channels, so a covariance matrix is only meaningful on the
channels its system records. The classifiers here work on a channel union:
every trial is zero-filled on the channels its system does not record, and
each system is described by a mask matrix selecting the channels it records.

:class:`MDMM` represents each class by the masked Riemannian mean of its
training covariance matrices [Yger2020]_. :class:`RecentredMDMM` first
recenters the covariance matrices of each subject by their Riemannian mean,
following Zanini et al. [Zanini2018]_, and then applies the same masked-mean
classification. Recentering removes the subject-specific shift of the
covariance distribution, which is the main obstacle when the training and
test systems record different subjects.
"""

import numpy as np
from pyriemann.classification import MDM
from pyriemann.geometry.base import invsqrtm
from pyriemann.geometry.distance import distance_riemann
from pyriemann.geometry.mean import maskedmean_riemann, mean_riemann


def _mask_matrix(mask):
    """Semi-orthogonal mask matrix of a system."""
    return np.eye(len(mask))[:, mask]


def _masked_block(cov, mask):
    """Covariance matrix restricted to the channels a system records."""
    matrix = _mask_matrix(mask)
    return matrix.T @ cov @ matrix


def _embed_block(block, mask, n_channels):
    """Place a masked block back on the channel union, zero elsewhere."""
    out = np.zeros((n_channels, n_channels))
    idx = np.flatnonzero(mask)
    out[np.ix_(idx, idx)] = block
    return out


def recenter_covariances(covs, masks, groups):
    """Recenter covariance matrices by group, on the masked channels.

    For each group (a subject when fitting, one subject/session when
    predicting) the Riemannian mean of the group's matrices is taken on the
    channels it records, and every matrix is whitened by it:
    ``C' = G^(-1/2) C G^(-1/2)``. After that the group's mean is the
    identity on its recorded channels, so subjects that were shifted apart
    end up on the same scale [Zanini2018]_.

    Parameters
    ----------
    covs : ndarray, shape (n_trials, n_channels, n_channels)
        Covariance matrices on the channel union, zero-filled on the
        channels each trial's system does not record.
    masks : sequence of ndarray, shape (n_channels,), dtype bool
        Boolean mask of the recorded channels, one per trial.
    groups : array-like, shape (n_trials,)
        Group label of each trial, e.g. the subject it comes from. Trials
        of one group must share one mask.

    Returns
    -------
    recentered : ndarray, shape (n_trials, n_channels, n_channels)
        Recentered covariance matrices on the channel union.
    """
    covs = np.asarray(covs)
    groups = np.asarray(groups)
    n_trials, n_channels, _ = covs.shape
    recentered = np.zeros_like(covs)
    for group in np.unique(groups):
        for mask in {tuple(mask) for mask in np.asarray(masks)[groups == group]}:
            mask = np.asarray(mask, dtype=bool)
            idx = np.flatnonzero(
                (groups == group) & np.all(np.asarray(masks) == mask, axis=1)
            )
            blocks = np.stack([_masked_block(covs[i], mask) for i in idx])
            center = mean_riemann(blocks)
            whitener = invsqrtm(center)
            for i in idx:
                block = _masked_block(covs[i], mask)
                recentered[i] = _embed_block(
                    whitener @ block @ whitener, mask, n_channels
                )
    return recentered


def _held_out(devices, training_devices):
    """The device missing from the training devices."""
    (device,) = set(devices) - set(training_devices)
    return device


class MDMM(MDM):
    """Minimum distance to masked Riemannian mean.

    ``masks`` maps each device to its boolean mask on the channel union. The
    mask applied at prediction is the one of the held-out device. To know the
    device of each training trial, and so the held-out device, it requests
    the ``device`` metadata.
    """

    def __init__(self, masks=None, metric="riemann", n_jobs=1):
        super().__init__(metric=metric, n_jobs=n_jobs)
        self.masks = masks

    def _mask(self, system):
        """Semi-orthogonal mask matrix of a system."""
        return np.eye(len(self.masks[system]))[:, self.masks[system]]

    def fit(self, X, y, *, device=None):
        if device is None:
            raise ValueError("MDMM needs the `device` metadata.")
        X, y = np.asarray(X), np.asarray(y)
        self.classes_ = np.unique(y)
        self.target_ = _held_out(self.masks, device)
        masks = [self._mask(d) for d in device]
        self.covmeans_ = np.stack(
            [
                maskedmean_riemann(X[y == c], [m for m, yi in zip(masks, y) if yi == c])
                for c in self.classes_
            ]
        )
        return self

    def _predict_distances(self, X):
        mask = self._mask(self.target_)
        maskedX = mask.T @ np.asarray(X) @ mask
        return np.stack(
            [distance_riemann(maskedX, mask.T @ G @ mask) for G in self.covmeans_], axis=1
        )


class RecentredMDMM(MDMM):
    """Minimum distance to masked mean, after recentering by subject.

    Each training subject's covariance matrices are recentered by their
    Riemannian mean before estimating the class centroids, and the
    test trials are recentered by their own (unlabelled) mean before classifying
    them. That only uses the covariance matrices, never the labels
    [Zanini2018]_.

    The test batch is recentered as a single subject/session. That matches
    how :class:`~moabb.evaluations.CrossSubjectEvaluation` scores a
    cross-system fold — one held-out subject/session per call — so do not
    mix trials of several subjects in a single ``predict`` call.
    """

    def fit(self, X, y, *, device=None, subject=None):
        if device is None:
            raise ValueError("RecentredMDMM needs the `device` metadata.")
        if subject is None:
            raise ValueError("RecentredMDMM needs the `subject` metadata.")
        X, y = np.asarray(X), np.asarray(y)
        masks = [self.masks[d] for d in device]
        X = recenter_covariances(X, masks, subject)
        return super().fit(X, y, device=device)

    def _predict_distances(self, X):
        X = np.asarray(X)
        masks = [self.masks[self.target_]] * len(X)
        X = recenter_covariances(X, masks, np.zeros(len(X), dtype=int))
        return super()._predict_distances(X)
