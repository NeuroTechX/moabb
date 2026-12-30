import logging
import warnings
from numbers import Integral

import numpy as np
import scipy.linalg as linalg
from joblib import Parallel, delayed
from mne import BaseEpochs
from pyriemann.estimation import Covariances, Shrinkage
from pyriemann.geometry.covariance import covariances, normalize
from pyriemann.geometry.mean import gmean
from scipy.special import xlogy
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cross_decomposition import CCA
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.validation import NotFittedError, check_is_fitted

from .utils import filterbank


log = logging.getLogger(__name__)


def _safe_corrcoef(a, b):
    """Return a finite correlation coefficient for 1D inputs."""
    a_c = a - a.mean()
    b_c = b - b.mean()
    denom = np.sqrt(np.dot(a_c, a_c) * np.dot(b_c, b_c))
    if denom <= 0 or not np.isfinite(denom):
        return -1.0
    corr = float(np.dot(a_c, b_c) / denom)
    return corr if np.isfinite(corr) else -1.0


def _normalize_score_matrix(scores):
    """Convert per-class scores to robust row-wise probabilities."""
    scores = np.asarray(scores, dtype=float)
    n_trials, n_classes = scores.shape
    if n_trials == 0:
        return np.zeros((0, n_classes), dtype=float)
    eps = 1e-12

    finite_mask = np.isfinite(scores)
    any_finite = finite_mask.any(axis=1)
    safe = np.where(finite_mask, scores, np.inf)
    min_finite = np.min(safe, axis=1, keepdims=True)
    min_finite = np.where(any_finite[:, None], min_finite, 0.0)
    rows = np.where(finite_mask, scores, min_finite)
    rows = rows - min_finite + eps
    denom = rows.sum(axis=1, keepdims=True)
    valid = any_finite[:, None] & np.isfinite(denom) & (denom > 0)
    return np.where(valid, rows / np.where(valid, denom, 1.0), 1.0 / n_classes)


def _infer_label_frequencies(X, y, classes, freq_map=None):
    """Infer numeric stimulus frequencies for each class label."""
    if freq_map is not None:
        missing = [cls for cls in classes if cls not in freq_map]
        if missing:
            raise ValueError(
                "freq_map is missing entries for class labels: "
                f"{missing}. Provide one frequency per class label."
            )
        inferred = {}
        for cls in classes:
            try:
                inferred[cls] = float(freq_map[cls])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Frequency for class label {cls!r} is not numeric: {freq_map[cls]!r}"
                ) from exc
        return inferred

    if len(y) != len(X):
        raise ValueError("X and y must have the same number of trials.")

    inv_event_id = {
        event_code: event_label for event_label, event_code in X.event_id.items()
    }
    label_to_codes = {}
    for label, event_code in zip(y, X.events[:, -1]):
        label_to_codes.setdefault(label, set()).add(int(event_code))

    def _to_float_or_none(value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    class_numeric = {cls: _to_float_or_none(cls) for cls in classes}
    class_vals = [v for v in class_numeric.values() if v is not None]
    class_labels_look_ordinal = False
    if len(class_vals) == len(classes):
        class_vals = sorted(class_vals)
        n_classes = len(classes)
        class_labels_look_ordinal = class_vals == list(
            range(n_classes)
        ) or class_vals == list(range(1, n_classes + 1))

    encoded = class_labels_look_ordinal or np.array_equal(y, X.events[:, -1])
    inferred = {}
    label_event_code = {}
    for cls in classes:
        event_codes = label_to_codes.get(cls, set())
        if len(event_codes) != 1:
            raise ValueError(
                "Could not infer a unique event code for class label "
                f"{cls!r}. Got codes: {sorted(event_codes)}. "
                "Provide freq_map to disambiguate."
            )
        event_code = next(iter(event_codes))
        label_event_code[cls] = event_code
        event_label = inv_event_id.get(event_code)
        if event_label is None:
            raise ValueError(
                f"Event code {event_code} is missing from X.event_id. "
                "Cannot infer stimulus frequency."
            )

        cls_float = class_numeric[cls]
        event_float = _to_float_or_none(event_label)

        if cls_float is not None and not encoded:
            inferred[cls] = cls_float
            continue
        if event_float is not None:
            inferred[cls] = event_float
            continue

        raise ValueError(
            "Could not infer numeric stimulus frequency for class label "
            f"{cls!r} from event label {event_label!r}. "
            "Use freq_map={class_label: frequency_hz}."
        )

    # MNE can name events after their triggers, including nonconsecutive codes.
    matches_event_codes = all(
        np.isclose(inferred[cls], label_event_code[cls]) for cls in classes
    )
    if encoded and matches_event_codes:
        raise ValueError(
            "Could not infer physical stimulus frequencies from class labels/events. "
            "Event names match trigger codes. "
            "Pass freq_map={class_label: frequency_hz} or fit with non-encoded labels."
        )

    return inferred


def _build_sinusoidal_references(class_freqs, n_harmonics, signal_length, n_times):
    """Build harmonic sine/cosine reference matrices for each class label."""
    times = np.linspace(0, signal_length, n_times)
    h_idx = np.arange(1, n_harmonics + 1, dtype=float)[:, None]
    base_phases = (2.0 * np.pi * h_idx) * times[None, :]
    references = {}
    for class_label, freq in class_freqs.items():
        phases = float(freq) * base_phases
        ref = np.empty((2 * n_harmonics, n_times), dtype=float)
        ref[0::2, :] = np.sin(phases)
        ref[1::2, :] = np.cos(phases)
        references[class_label] = ref
    return references


def _score_matrix_from_trials(X, classes, score_trial_fn):
    """Compute class-score matrix for all trials in ``X``."""
    X_trials = X.get_data(copy=False) if isinstance(X, BaseEpochs) else X
    scores = np.zeros((len(X_trials), len(classes)))
    for trial_idx, trial in enumerate(X_trials):
        scores[trial_idx, :] = score_trial_fn(trial)
    return scores


def _fb_weights(n_fbands):
    return [(i + 1) ** -1.25 + 0.25 for i in range(n_fbands)]


def _fb_corr_scores(
    X,
    sfreq,
    n_fbands,
    n_classes,
    peaks,
    one_hot,
    templates,
    weights,
    is_ensemble,
    center=False,
):
    """Compute filterbank correlation array of shape (n_trials, n_fbands, n_classes)."""
    X_data = X.get_data(copy=False) if isinstance(X, BaseEpochs) else np.asarray(X)
    if X_data.ndim == 2:
        X_data = X_data[np.newaxis, ...]
    n_trials = X_data.shape[0]
    corr_array = np.zeros((n_trials, n_fbands, n_classes))

    for band_n in range(n_fbands):
        X_filter = filterbank(X_data, sfreq, band_n, peaks)
        if X_filter.ndim == 2:
            X_filter = X_filter[np.newaxis, ...]
        if center:
            X_filter = X_filter - X_filter.mean(axis=-1, keepdims=True)
        X_T = np.swapaxes(X_filter, 1, 2)
        if is_ensemble:
            w_ens = weights[band_n].T
            X_proj = np.dot(X_T, w_ens).reshape(n_trials, -1)
            X_c = X_proj - X_proj.mean(axis=1, keepdims=True)
            X_norm = np.linalg.norm(X_c, axis=1)

        for _freq, k in one_hot.items():
            template = templates[k, band_n]
            if is_ensemble:
                w = w_ens
            else:
                w = weights[band_n, k]
                X_proj = np.dot(X_T, w).reshape(n_trials, -1)
                X_c = X_proj - X_proj.mean(axis=1, keepdims=True)
                X_norm = np.linalg.norm(X_c, axis=1)

            t_vec = np.dot(template.T, w).ravel()
            t_c = t_vec - t_vec.mean()
            denom = X_norm * np.linalg.norm(t_c)
            corr_array[:, band_n, k] = np.divide(
                X_c @ t_c, denom, out=np.full(n_trials, -1.0), where=denom > 0
            )

    return corr_array


def _reproducibility_filters(S, Q):
    """Spatial filters maximizing ``w' S w / w' Q w``, best first.

    The problem is solved in the space spanned by the data. When channels are
    linearly dependent (average reference, interpolated or flat channels), ``Q``
    is singular, and in its null space the ratio is only rounding noise that can
    exceed the one of every useful filter.

    Parameters
    ----------
    S : numpy.ndarray
        Symmetric covariance between trials, of shape ``(n_channels, n_channels)``.
    Q : numpy.ndarray
        Covariance of the data, of shape ``(n_channels, n_channels)``.

    Returns
    -------
    W : numpy.ndarray
        Filters of unit norm, of shape ``(n_channels, rank of Q)``.
    """
    scale = np.sqrt(np.diag(Q))  # channels can have different units
    scale[scale <= 1e-9 * scale.max()] = np.inf  # flat channels
    variances, axes = linalg.eigh(Q / np.outer(scale, scale))
    if variances[-1] <= 0:  # no signal at all, every filter is equally good
        return axes
    # a direction with 1e-6 of the largest amplitude is rounding noise
    keep = variances >= 1e-12 * variances[-1]
    whitening = axes[:, keep] / np.sqrt(variances[keep]) / scale[:, None]
    _, W = linalg.eigh(whitening.T @ S @ whitening)
    W = whitening @ W[:, ::-1]
    return W / np.linalg.norm(W, axis=0)


def _predict_labels_from_scores(scores, classes):
    """Return class labels of maximal score for each trial."""
    winners = np.argmax(scores, axis=1)
    return [classes[int(class_idx)] for class_idx in winners]


def _cca_qr_basis(M):
    """Orthonormal column basis of centered (n_samples, n_features) matrix."""
    M_c = M - M.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(M_c, axis=0)
    nz = norms > 0
    if not np.any(nz):
        return None
    # Column-normalize so rank detection is invariant to channel amplitude scaling.
    M_nz = M_c[:, nz] / norms[nz]
    Q, R = np.linalg.qr(M_nz, mode="reduced")
    if R.size == 0:
        return None
    diag = np.abs(np.diag(R))
    max_d = diag.max()
    if max_d <= 0 or not np.isfinite(max_d):
        return None
    if np.all(diag > max_d * 1e-12):
        return Q
    # An arbitrary QR direction for a dependent column can skew later columns.
    return linalg.orth(M_nz, rcond=1e-12)


def _cca_max_corr_from_qr(Q_x, Q_y):
    """Largest canonical correlation between two orthonormal column bases."""
    if Q_x is None or Q_y is None:
        return -1.0
    s = linalg.svdvals(Q_x.T @ Q_y)
    if s.size == 0 or not np.isfinite(s[0]):
        return -1.0
    return float(np.clip(s[0], 0.0, 1.0))


def _cca_trial_scores(cca, trial, references, classes):
    """Compute per-class CCA correlation scores for one trial."""
    Q_x = _cca_qr_basis(trial.T)
    if Q_x is None:
        return np.full(len(classes), -1.0)
    scores = np.zeros(len(classes))
    for class_idx, class_label in enumerate(classes):
        Q_y = _cca_qr_basis(references[class_label].T)
        scores[class_idx] = _cca_max_corr_from_qr(Q_x, Q_y)
    return scores


def _cca_scores_from_trials(X, classes, references, whiten=False):
    """Vectorized CCA score matrix across all trials and classes using shared reference QR."""
    X_trials = X.get_data(copy=False) if isinstance(X, BaseEpochs) else X
    n_trials = len(X_trials)
    n_classes = len(classes)
    if n_trials == 0:
        return np.zeros((0, n_classes))
    if whiten:
        X_trials = _whitening(X_trials)
    ref_qrs = [_cca_qr_basis(references[cls].T) for cls in classes]
    scores = np.empty((n_trials, n_classes), dtype=float)
    for t_idx in range(n_trials):
        Q_x = _cca_qr_basis(X_trials[t_idx].T)
        if Q_x is None:
            scores[t_idx, :] = -1.0
            continue
        for c_idx, Q_y in enumerate(ref_qrs):
            scores[t_idx, c_idx] = _cca_max_corr_from_qr(Q_x, Q_y)
    return scores


def _signed_squared_fusion(correlations):
    """Fuse correlations with sign-preserving quadratic weighting."""
    return sum(np.sign(corr) * (corr**2) for corr in correlations)


def _cca_corr_and_x_weight(X_c, Q_x, R_x, nz_x, Q_y):
    """Return (r, w_x) for 1-component CCA between centered X_c (T, C) and Q_y (T, K)."""
    if Q_x is None or Q_y is None:
        return -1.0, np.zeros((X_c.shape[1], 1))
    M = Q_x.T @ Q_y
    U, s, _ = linalg.svd(M, full_matrices=False)
    if s.size == 0 or not np.isfinite(s[0]):
        return -1.0, np.zeros((X_c.shape[1], 1))
    r = float(np.clip(s[0], 0.0, 1.0))
    w_nz = linalg.lstsq(R_x, U[:, :1])[0]
    w_x = np.zeros((X_c.shape[1], 1), dtype=float)
    w_x[nz_x] = w_nz
    return r, w_x


def _ecca_scores_from_trials(
    X, classes, templates, references, template_weights, *, transfer=False
):
    """Score eCCA or omit the direct template CCA term for transfer."""
    X_trials = X.get_data(copy=False) if isinstance(X, BaseEpochs) else X
    n_trials = len(X_trials)
    n_classes = len(classes)
    if n_trials == 0:
        return np.zeros((0, n_classes))

    ref_qrs = [_cca_qr_basis(references[cls].T) for cls in classes]
    if not transfer:
        tpl_qrs = [_cca_qr_basis(templates[cls].T) for cls in classes]
    tpl_Ts = [templates[cls].T for cls in classes]
    w_tpls = [template_weights[cls] for cls in classes]
    tpl_proj_r4 = [(tpl_T @ w_t).ravel() for tpl_T, w_t in zip(tpl_Ts, w_tpls)]

    scores = np.empty((n_trials, n_classes), dtype=float)
    for t_idx in range(n_trials):
        X_T = X_trials[t_idx].T
        X_c = X_T - X_T.mean(axis=0, keepdims=True)
        norms_x = np.linalg.norm(X_c, axis=0)
        nz_x = norms_x > 0
        if np.any(nz_x):
            Q_x = _cca_qr_basis(X_T)
            R_x = None if Q_x is None else Q_x.T @ X_c[:, nz_x]
        else:
            Q_x, R_x = None, None

        for c_idx in range(n_classes):
            r1, w_xy = _cca_corr_and_x_weight(X_c, Q_x, R_x, nz_x, ref_qrs[c_idx])
            r2 = 0.0 if transfer else _cca_max_corr_from_qr(Q_x, tpl_qrs[c_idx])
            r3 = _safe_corrcoef((X_T @ w_xy).ravel(), (tpl_Ts[c_idx] @ w_xy).ravel())
            r4 = _safe_corrcoef((X_T @ w_tpls[c_idx]).ravel(), tpl_proj_r4[c_idx])
            scores[t_idx, c_idx] = _signed_squared_fusion([r1, r2, r3, r4])
    return scores


class SSVEP_CCA(ClassifierMixin, BaseEstimator):
    """Classifier based on Canonical Correlation Analysis for SSVEP.

    Canonical Correlation Analysis (CCA) is a multivariate statistical method
    used to find linear relationships between two sets of variables. For SSVEP
    detection, CCA finds spatial filters that maximize the correlation between
    multi-channel EEG signals and predefined sinusoidal reference signals at
    stimulation frequencies [1]_.

    **Mathematical Formulation**

    Given multi-channel EEG signal :math:`\\mathbf{X} \\in \\mathbb{R}^{N_c \\times N_s}`
    and reference signal :math:`\\mathbf{Y}_f \\in \\mathbb{R}^{2N_h \\times N_s}`, CCA
    finds weight vectors :math:`\\mathbf{w}_x` and :math:`\\mathbf{w}_y` that maximize
    the correlation between linear combinations :math:`x = \\mathbf{X}^T \\mathbf{w}_x`
    and :math:`y = \\mathbf{Y}_f^T \\mathbf{w}_y`:

    .. math::

        \\max_{\\mathbf{w}_x, \\mathbf{w}_y}
        \\rho(x, y) = \\frac{E[\\mathbf{w}_x^T \\mathbf{X} \\mathbf{Y}_f^T \\mathbf{w}_y]}
        {\\sqrt{E[\\mathbf{w}_x^T \\mathbf{X} \\mathbf{X}^T \\mathbf{w}_x]
        E[\\mathbf{w}_y^T \\mathbf{Y}_f \\mathbf{Y}_f^T \\mathbf{w}_y]}}

    **Reference Signal Construction**

    The reference signals :math:`\\mathbf{Y}_f` for stimulus frequency :math:`f` consist
    of sine and cosine pairs at the fundamental frequency and its harmonics:

    .. math::

        \\mathbf{Y}_f = \\begin{bmatrix}
        \\sin(2\\pi f t) \\\\
        \\cos(2\\pi f t) \\\\
        \\sin(2\\pi \\cdot 2f \\cdot t) \\\\
        \\cos(2\\pi \\cdot 2f \\cdot t) \\\\
        \\vdots \\\\
        \\sin(2\\pi \\cdot N_h \\cdot f \\cdot t) \\\\
        \\cos(2\\pi \\cdot N_h \\cdot f \\cdot t)
        \\end{bmatrix}

    where :math:`N_h` is the number of harmonics and :math:`t` is the time vector.

    **Classification Rule**

    For a test signal :math:`\\mathbf{X}`, the predicted class is the stimulus
    frequency that yields the maximum canonical correlation:

    .. math::

        \\hat{f} = \\arg\\max_{f \\in \\mathcal{F}} \\rho_f

    where :math:`\\mathcal{F}` is the set of stimulus frequencies and :math:`\\rho_f`
    is the canonical correlation between the test signal and reference :math:`\\mathbf{Y}_f`.

    Parameters
    ----------
    n_harmonics : int
        Number of harmonics :math:`N_h` to include in the reference signal.
        Higher values capture more harmonic components of the SSVEP response.
        Defaults to ``3``.
    freq_map : dict or None
        Optional explicit mapping ``{class_label: stimulus_frequency_hz}``.
        If None, use numeric stimulus labels. Encoded classes require frequency
        names in ``X.event_id`` distinct from the trigger codes.
        Defaults to ``None``.
    n_fbands : int or None
        By default, apply CCA without additional filtering. Set e.g.
        ``n_fbands=3`` for filter-bank CCA on broadband epochs with at
        least three distinct frequencies below Nyquist. Average raw
        correlations across TRCA sub-bands with weights
        :math:`m^{-1.25} + 0.25` starting at :math:`m=1`. Use at most
        one band per class. Large counts can repeat the highest band
        when the filter reaches its upper cutoff.

    Attributes
    ----------
    classes_ : numpy.ndarray
        Class labels in the same label space as ``y``,
        of shape ``(n_classes,)``.
    freqs_ : list of str
        List of stimulus frequencies extracted from training data.
    one_hot_ : dict
        Mapping from class labels to class indices.
    slen_ : float
        Signal length in seconds.
    le_ : :class:`sklearn.preprocessing.LabelEncoder`
        Fitted label encoder for frequency strings.
    Yf : dict
        Dictionary mapping class labels to reference signals
        :math:`\\mathbf{Y}_f` of shape ``(2 * n_harmonics, n_times)``.

    References
    ----------
    .. [1] Bin, G., Gao, X., Yan, Z., Hong, B., & Gao, S. (2009). An online
           multi-channel SSVEP-based brain-computer interface using a
           canonical correlation analysis method. Journal of neural
           engineering, 6(4), 046002.
           https://doi.org/10.1088/1741-2560/6/4/046002

    Notes
    -----
    .. versionchanged:: 1.1.0
       Use MNE Epochs object as input data instead of numpy array, fix label encoding.
    """

    n_fbands = None  # Models saved before filter-bank support.

    def __init__(self, n_harmonics=3, freq_map=None, n_fbands=None):
        self.n_fbands = n_fbands
        self.Yf = {}
        self.cca = CCA(n_components=1)
        self.n_harmonics = n_harmonics
        self.freq_map = freq_map
        self.classes_ = []
        self.one_hot_ = {}
        self.class_freqs_ = {}
        self._le, self._slen, self._freqs = None, None, []

    def fit(self, X, y, sample_weight=None):
        """Compute reference sinusoid signal.

        These sinusoid are generated for each frequency in the dataset

        Parameters
        ----------
        X : :class:`mne.Epochs`
            The training data as MNE Epochs object.
        y : numpy.ndarray
            Label vector with frequency strings for each trial,
            of shape ``(n_trials,)``.
        sample_weight : Unused,
            Only for compatibility with scikit-learn

        Returns
        -------
        self : ``SSVEP_CCA``
            Instance of classifier.
        """
        if not isinstance(X, BaseEpochs):
            raise ValueError("X should be an MNE Epochs object.")

        y = np.asarray(y)
        self.slen_ = X.times[-1] - X.times[0]
        n_times = len(X.times)

        self.freqs_ = list(np.unique(y))
        self.classes_ = np.array(
            self.freqs_, dtype=y.dtype if y.dtype != object else object
        )
        self.le_ = LabelEncoder().fit(self.freqs_)
        self.one_hot_ = {label: idx for idx, label in enumerate(self.classes_)}
        self.sfreq_ = X.info["sfreq"]
        self.class_freqs_ = _infer_label_frequencies(X, y, self.classes_, self.freq_map)
        if self.n_fbands is not None:
            n_classes = len(self.classes_)
            peaks = set(self.class_freqs_.values())
            if len(peaks) != n_classes or not all(0 < f < self.sfreq_ / 2 for f in peaks):
                raise ValueError("Expected distinct frequencies between 0 and Nyquist")
            if (
                isinstance(self.n_fbands, bool)
                or not isinstance(self.n_fbands, Integral)
                or not 1 <= self.n_fbands <= n_classes
            ):
                raise ValueError("n_fbands must be an integer from 1 to n_classes")
        self.Yf = _build_sinusoidal_references(
            self.class_freqs_, self.n_harmonics, self.slen_, n_times
        )
        return self

    def _scores(self, X):
        check_is_fitted(
            self, ["freqs_", "classes_", "one_hot_", "slen_", "le_", "class_freqs_"]
        )
        if self.n_fbands is None:
            return _cca_scores_from_trials(X, self.classes_, self.Yf)
        data = X.get_data(copy=False) if isinstance(X, BaseEpochs) else X
        peaks = list(self.class_freqs_.values())
        bands = [
            _cca_scores_from_trials(
                filterbank(data, self.sfreq_, i, peaks), self.classes_, self.Yf
            )
            for i in range(self.n_fbands)
        ]
        return np.average(bands, axis=0, weights=_fb_weights(self.n_fbands))

    def predict(self, X):
        """Predict is made by taking the maximum correlation coefficient.

        Parameters
        ----------
        X : :class:`mne.Epochs`
            The data to predict as MNE Epochs object.

        Returns
        -------
        y : list of int
            Predicted labels.
        """
        return _predict_labels_from_scores(self._scores(X), self.classes_)

    def predict_proba(self, X):
        """Probability could be computed from the correlation coefficient.

        Parameters
        ----------
        X : :class:`mne.Epochs`
            The data to predict as MNE Epochs object.

        Returns
        -------
        proba : numpy.ndarray
            Probability of each class for each trial,
            of shape ``(n_trials, n_classes)``.
        """
        return _normalize_score_matrix(self._scores(X))


class SSVEP_TRCA(ClassifierMixin, BaseEstimator):
    """Task-Related Component Analysis (TRCA) method for SSVEP detection [1]_.

    TRCA is a data-driven spatial filtering approach that enhances SSVEP detection
    by maximizing the reproducibility of task-related EEG components across multiple
    trials. Unlike CCA which uses predefined sinusoidal references, TRCA learns
    optimal spatial filters directly from the training data.

    **Mathematical Formulation**

    Given :math:`N_t` training trials :math:`\\mathbf{X}^{(h)} \\in \\mathbb{R}^{N_c \\times N_s}`
    for a stimulus frequency, TRCA finds the optimal spatial filter :math:`\\mathbf{w}` that
    maximizes the inter-trial covariance while constraining the variance:

    .. math::

        \\hat{\\mathbf{w}} = \\arg\\max_{\\mathbf{w}}
        \\frac{\\mathbf{w}^T \\mathbf{S} \\mathbf{w}}{\\mathbf{w}^T \\mathbf{Q} \\mathbf{w}}

    **Inter-trial Covariance Matrix S**

    The matrix :math:`\\mathbf{S}` captures the covariance between different trials:

    .. math::

        S_{j_1, j_2} = \\sum_{h_1=1}^{N_t} \\sum_{h_2=1, h_2 \\neq h_1}^{N_t}
        \\text{Cov}(x_{j_1}^{(h_1)}(t), x_{j_2}^{(h_2)}(t))

    where :math:`x_j^{(h)}(t)` is the signal from channel :math:`j` in trial :math:`h`.

    **Variance Constraint Matrix Q**

    The matrix :math:`\\mathbf{Q}` represents the pooled variance across all trials:

    .. math::

        \\mathbf{Q} = \\sum_{h=1}^{N_t} \\mathbf{X}^{(h)} (\\mathbf{X}^{(h)})^T

    **Generalized Eigenvalue Problem**

    The optimization is solved as a generalized eigenvalue problem:

    .. math::

        \\mathbf{S} \\mathbf{w} = \\lambda \\mathbf{Q} \\mathbf{w}

    The eigenvector corresponding to the largest eigenvalue gives the optimal
    spatial filter :math:`\\hat{\\mathbf{w}}`.

    **Template Construction**

    For each stimulus frequency :math:`f_n`, the template is the average of
    spatially filtered training trials:

    .. math::

        \\bar{\\mathbf{X}}_n = \\frac{1}{N_t} \\sum_{h=1}^{N_t} \\mathbf{X}_n^{(h)}

    **Ensemble TRCA**

    The ensemble method combines spatial filters from all stimulus frequencies
    into a filter bank :math:`\\mathbf{W} = [\\mathbf{w}_1, \\mathbf{w}_2, ..., \\mathbf{w}_{N_f}]`
    for improved robustness.

    **Filter Bank Approach**

    To capture harmonic components, EEG signals are decomposed into :math:`N_m`
    sub-bands using a filter bank. The correlation coefficient for sub-band :math:`m` is:

    .. math::

        r_n^{(m)} = \\rho\\left((\\mathbf{X}^{(m)})^T \\mathbf{W}^{(m)},
        (\\bar{\\mathbf{X}}_n^{(m)})^T \\mathbf{W}^{(m)}\\right)

    **Classification Rule**

    The final feature combines sub-band correlations with weights :math:`a^{(m)} = m^{-1.25} + 0.25`:

    .. math::

        \\rho_n = \\sum_{m=1}^{N_m} a^{(m)} \\cdot (r_n^{(m)})^2

    The predicted class is: :math:`\\hat{\\tau} = \\arg\\max_n \\rho_n`

    Parameters
    ----------
    n_fbands : int
        Number of sub-bands :math:`N_m` for the filter bank decomposition.
        Each sub-band captures different harmonic components of the SSVEP.
        Defaults to ``5``.

    is_ensemble : bool
        If True, use ensemble TRCA which combines spatial filters from all
        stimulus frequencies for improved robustness. If False, use only
        the class-specific spatial filter. Defaults to ``True``.

    method : str
        Method for computing the inter-trial covariance matrix :math:`\\mathbf{S}`.
        Defaults to ``'original'``.

        - ``'original'``: Euclidean mean as in the original paper [1]_.
        - ``'riemann'``: Geodesic (Riemannian) mean, more robust to outliers
          but sensitive to ill-conditioned matrices.
        - ``'logeuclid'``: Log-Euclidean mean, a computationally stable
          alternative to the Riemannian mean.

    estimator : str
        Covariance estimator for regularization. Defaults to ``'scm'``.
        Options include:

        - ``'scm'``: Sample covariance matrix (no regularization, as in [1]_).
        - ``'lwf'``: Ledoit-Wolf shrinkage estimator.
        - ``'oas'``: Oracle Approximating Shrinkage estimator.
        - ``'schaefer'``: Schäfer-Strimmer shrinkage estimator.

    Attributes
    ----------
    fb_coefs : list of float
        Sub-band weights :math:`a^{(m)} = m^{-1.25} + 0.25` for filter bank fusion,
        of length ``n_fbands``.
    classes_ : numpy.ndarray
        Encoded class labels extracted at fit time,
        of shape ``(n_classes,)``.
    n_classes : int
        Number of unique stimulus frequencies/classes.
    templates_ : numpy.ndarray
        Average templates :math:`\\bar{\\mathbf{X}}_n^{(m)}` for each class and sub-band,
        of shape ``(n_classes, n_fbands, n_channels, n_samples)``.
    weights_ : numpy.ndarray
        Spatial filter weights :math:`\\mathbf{w}_n^{(m)}` for each sub-band and class,
        of shape ``(n_fbands, n_classes, n_channels)``.
    freqs_ : list of str
        List of stimulus frequencies from training data.
    peaks_ : numpy.ndarray
        Numeric frequency values for filter bank design,
        of shape ``(n_classes,)``.
    sfreq_ : float
        Sampling frequency of the training data.

    References
    ----------
    .. [1] M. Nakanishi, Y. Wang, X. Chen, Y.-T. Wang, X. Gao, and T.-P. Jung,
           "Enhancing detection of SSVEPs for a high-speed brain speller using
           task-related component analysis",
           IEEE Trans. Biomed. Eng, 65(1):104-112, 2018.
           https://doi.org/10.1109/TBME.2017.2694818

    See Also
    --------
    SSVEP_CCA : CCA-based SSVEP classifier using sinusoidal references.
    SSVEP_MsetCCA : Multi-set CCA for learning optimal references from data.

    Notes
    -----
    Code based on the MATLAB implementation from the authors of [1]_:
    https://github.com/mnakanishi/TRCA-SSVEP

    .. versionadded:: 0.4.4

    .. versionchanged:: 1.1.1
       TRCA implementation works with MNE Epochs object, fix labels encoding issue.
    """

    def __init__(self, n_fbands=5, is_ensemble=True, method="original", estimator="scm"):
        self.is_ensemble = is_ensemble
        self.estimator = estimator
        self.method = method
        self.n_fbands = n_fbands
        self.fb_coefs = _fb_weights(self.n_fbands)
        self.one_hot_, self.one_inv_ = {}, {}
        self.sfreq_, self.freqs_, self.peaks_ = None, None, None
        self.le_, self.classes_, self.n_classes = None, None, None
        self.templates_, self.weights_ = None, None

    def _Q_S_estim(self, data):
        # Check if X is a single trial (test data) or not
        if data.ndim == 2:
            data = data[np.newaxis, ...]

        # Get data shape
        n_trials, n_channels, n_samples = data.shape

        if self.estimator in ("scm", "lwf", "oas") and n_channels > 1:
            data_c = data.astype(float) - np.mean(data, axis=-1, keepdims=True)
            UX = (
                data.transpose(1, 0, 2)
                .reshape(n_channels, n_samples * n_trials)
                .astype(float)
            )
            UX -= np.mean(UX, axis=1, keepdims=True)
            if self.estimator == "scm":
                sum_x = data_c.sum(axis=0)
                S_scm = (
                    sum_x @ sum_x.T - np.einsum("tcs,tds->cd", data_c, data_c)
                ) / n_samples
                Q = (UX @ UX.T) / (n_samples * n_trials)
                return S_scm, Q

            # For isotropic shrinkage (lwf, oas) on stacked 2*n_channels [x_i; x_j],
            # the off-diagonal block of (1 - s_{ij}) * C_scm + s_{ij} * mu * I is
            # exact (1 - s_{ij}) * (x_i @ x_j.T / n_samples), since I is zero off-diagonal.
            p = 2 * n_channels
            C_trials = np.einsum("tcs,tds->tcd", data_c, data_c) / n_samples
            tr_C = np.trace(C_trials, axis1=1, axis2=2)
            tr_C2_diag = np.einsum("tcd,tcd->t", C_trials, C_trials)
            Cross_all = np.einsum("ics,jds->ijcd", data_c, data_c, optimize=True)
            Cross_all /= n_samples
            off_fro2 = 2.0 * np.einsum("ijcd,ijcd->ij", Cross_all, Cross_all)
            tr_S_pair = tr_C[:, None] + tr_C[None, :]
            tr_S2_pair = tr_C2_diag[:, None] + tr_C2_diag[None, :] + off_fro2

            if self.estimator == "oas":
                alpha = 1.0 - 2.0 / p
                beta = (n_samples + 1.0 - 2.0 / p) * (p - 1.0)
                num = alpha * tr_S2_pair + tr_S_pair * tr_S_pair
                den = beta * (tr_S2_pair - (tr_S_pair * tr_S_pair) / p)
                shrink = np.where(den == 0, 1.0, np.minimum(num / den, 1.0))
            else:
                # Sum channel powers before multiplying pairs of trials.
                power = np.einsum("tcs,tcs->ts", data_c, data_c)
                power_products = power @ power.T
                sum_X2_t = power_products.diagonal()
                sum_X2_pair = sum_X2_t[:, None] + sum_X2_t[None, :] + 2.0 * power_products
                b_hat2 = (sum_X2_pair / n_samples - n_samples * tr_S2_pair) / (
                    n_samples * n_samples
                )
                d_hat2 = tr_S2_pair - (tr_S_pair * tr_S_pair) / p
                shrink = np.where(d_hat2 == 0, 0.0, np.clip(b_hat2 / d_hat2, 0.0, 1.0))

            weights_pair = 1.0 - shrink
            np.fill_diagonal(weights_pair, 0.0)
            S = np.einsum("ij,ijcd->cd", weights_pair, Cross_all)
            Q = np.squeeze(
                Covariances(estimator=self.estimator).fit_transform(UX[np.newaxis, ...])
            )
            return S, Q

        # Initialize S matrix
        S = np.zeros((n_channels, n_channels))

        # Estimate covariance between every trial and the rest of the trials (excluding itself)
        for trial_i in range(n_trials - 1):
            # Mean centering (over time, per channel) on a copy, so the
            # caller's array is left untouched
            x1 = np.squeeze(data[trial_i, :, :]).astype(float)
            x1 = x1 - np.mean(x1, axis=-1, keepdims=True)

            # Select a second trial that is different
            for trial_j in range(trial_i + 1, n_trials):
                x2 = np.squeeze(data[trial_j, :, :]).astype(float)
                x2 = x2 - np.mean(x2, axis=-1, keepdims=True)

                # Put the two trials together
                X = np.concatenate((x1, x2), axis=0)

                if n_channels == 1:
                    X = X.reshape((n_channels, len(X)))

                # Regularized covariance estimate
                cov = Covariances(estimator=self.estimator).fit_transform(
                    X[np.newaxis, ...]
                )
                cov = np.squeeze(cov)

                # Compute empirical covariance between the two selected trials and sum it
                if n_channels > 1:
                    S = S + cov[:n_channels, n_channels:] + cov[n_channels:, :n_channels]

                else:
                    S = S + cov + cov

        # Concatenate all the trials
        UX = (
            data.transpose(1, 0, 2)
            .reshape(n_channels, n_samples * n_trials)
            .astype(float)
        )

        # Mean centering
        UX -= np.mean(UX, 1)[:, None]
        cov = Covariances(estimator=self.estimator).fit_transform(UX[np.newaxis, ...])
        Q = np.squeeze(cov)

        return S, Q

    def _Q_S_estim_riemann(self, data):
        # Check if X is a single trial (test data) or not
        if data.ndim == 2:
            data = data[np.newaxis, ...]

        # Get data shape
        n_trials, n_channels, n_samples = data.shape

        # Concatenate all the trials
        UX = (
            data.transpose(1, 0, 2)
            .reshape(n_channels, n_samples * n_trials)
            .astype(float)
        )
        UX -= np.mean(UX, axis=1, keepdims=True)

        if self.estimator == "scm":
            Q = (UX @ UX.T) / (n_samples * n_trials)
            data_c = data - np.mean(data, axis=-1, keepdims=True)
            S = (2.0 / n_samples) * np.einsum("tcs,tds->tcd", data_c, data_c)
        else:
            X = np.concatenate((data, data), axis=1)
            cov = Covariances(estimator=self.estimator).fit_transform(UX[np.newaxis, ...])
            Q = np.squeeze(cov)
            cov = Covariances(estimator=self.estimator).fit_transform(X)
            S = cov[:, :n_channels, n_channels:] + cov[:, n_channels:, :n_channels]

        # Symmetrize, shrink, and trace-normalize so that the Riemannian /
        # log-Euclidean mean operates on well-conditioned SPD matrices.
        S = (S + S.transpose(0, 2, 1)) / 2
        S = Shrinkage(shrinkage=0.01).fit_transform(S)
        S = normalize(S, "trace")

        S_mean = gmean(S, metric=self.method)

        return S_mean, Q

    def _compute_trca(self, X):
        """Computation of TRCA spatial filters.

        Parameters
        ----------
        X : numpy.ndarray
            Training data, of shape ``(n_trials, n_channels, n_samples)``.

        Returns
        -------
        W : numpy.ndarray
            Weight coefficients for electrodes which can be used as
            a spatial filter, of shape ``(n_channels,)``.
        """

        if self.method == "original":
            S, Q = self._Q_S_estim(X)
        elif self.method == "riemann" or self.method == "logeuclid":
            S, Q = self._Q_S_estim_riemann(X)
        else:
            raise ValueError(
                "Method should be either 'original', 'riemann' or 'logeuclid'."
            )

        W = _reproducibility_filters(S, np.atleast_2d(Q))
        return W[:, 0], W

    def fit(self, X, y):
        """Extract spatial filters and templates from the given calibration
        data.

        Parameters
        ----------
        X : :class:`mne.Epochs`
            Training data. Trials are grouped by class, divided in n_fbands bands by
            the filterbank approach and then used to calculate weight vectors and
            templates for each class and band.

        y : numpy.ndarray
            Label vector in respect to X, of shape ``(n_trials,)``.

        Returns
        -------
        self : ``CCA``
            Instance of classifier.
        """
        if not isinstance(X, BaseEpochs):
            raise ValueError("X should be an MNE Epochs object.")

        y = np.array(y)
        n_channels, n_samples = X.info["nchan"], len(X.times)
        self.sfreq_ = X.info["sfreq"]
        self.freqs_ = list(np.unique(y))
        self.peaks_ = np.array([float(f) for f in self.freqs_])
        self.fb_coefs = _fb_weights(self.n_fbands)
        self.le_ = LabelEncoder().fit(self.freqs_)
        self.classes_ = np.asarray(self.freqs_)
        self.n_classes = len(self.classes_)
        self.one_hot_, self.one_inv_ = {}, {}
        for k, i in enumerate(self.freqs_):
            self.one_hot_[i] = k
            self.one_inv_[k] = i
        if self.n_fbands > len(self.peaks_):
            log.warning("Try with lower n_fbands if there is an error.")

        # Initialize the final arrays
        self.templates_ = np.zeros((self.n_classes, self.n_fbands, n_channels, n_samples))
        self.weights_ = np.zeros((self.n_fbands, self.n_classes, n_channels))

        X_data = X.get_data(copy=False)
        class_masks = {k: (y == freq) for freq, k in self.one_hot_.items()}
        for band_n in range(self.n_fbands):
            X_filter_all = filterbank(X_data, self.sfreq_, band_n, self.peaks_)
            for k, mask in class_masks.items():
                X_filter = X_filter_all[mask]
                w_best, _ = self._compute_trca(X_filter)
                self.templates_[k, band_n, :, :] = np.mean(X_filter, axis=0)
                self.weights_[band_n, k, :] = w_best

        return self

    def predict(self, X):
        """Make predictions on unseen data.

        The new data observation X will be filtered
        with weights previously extracted and compared to the templates to assess
        similarity with each of them and select a class based on the maximal value.

        Parameters
        ----------
        X : :class:`mne.Epochs`
            Testing data. This will be divided in self.n_fbands using the filterbank approach,
            then it will be transformed by the different spatial filters and compared to the
            previously fit templates according to the selected method for analysis (ensemble or
            not). Finally, correlation scores for all sub-bands of each class will be combined,
            resulting on a single correlation score per class, from which the maximal one is
            identified as the predicted class of the data.

        Returns
        -------
        y_pred : numpy.ndarray
            Prediction vector in respect to X, of shape ``(n_trials,)``.
        """

        # Check is fit had been called
        check_is_fitted(
            self,
            [
                "classes_",
                "n_classes",
                "peaks_",
                "one_hot_",
                "one_inv_",
                "freqs_",
                "le_",
                "sfreq_",
            ],
        )
        if self.n_classes is None:
            raise NotFittedError(
                "This SSVEP_TRCA instance is not fitted yet. "
                "Call 'fit' with appropriate arguments before using this method."
            )

        corr_array = _fb_corr_scores(
            X,
            self.sfreq_,
            self.n_fbands,
            self.n_classes,
            self.peaks_,
            self.one_hot_,
            self.templates_,
            self.weights_,
            self.is_ensemble,
        )
        rhos = np.tensordot(corr_array, self.fb_coefs, axes=([1], [0]))
        taus = np.argmax(rhos, axis=1)
        if len(rhos):
            self.rho = rhos[-1]
            self.tau = taus[-1]
        return [self.one_inv_[tau] for tau in taus]

    def predict_proba(self, X):
        """Make predictions on unseen data with the associated probabilities.

        The new data observation X will be filtered
        with weights previously extracted and compared to the templates to assess
        similarity with each of them and select a class based on the maximal value.

        Parameters
        ----------
        X : numpy.ndarray
            Testing data, of shape ``(n_trials, n_channels, n_samples)``.
            This will be divided in self.n_fbands using the filter-bank approach,
            then it will be transformed by the different spatial filters and compared to the
            previously fit templates according to the selected method for analysis (ensemble or
            not). Finally, correlation scores for all sub-bands of each class will be combined,
            resulting on a single correlation score per class, from which the maximal one is
            identified as the predicted class of the data.

        Returns
        -------
        y_pred : numpy.ndarray
            Prediction vector in respect to X, of shape ``(n_trials,)``.
        """

        # Check is fit had been called
        check_is_fitted(
            self,
            [
                "classes_",
                "n_classes",
                "peaks_",
                "one_hot_",
                "one_inv_",
                "freqs_",
                "le_",
                "sfreq_",
            ],
        )
        if self.n_classes is None:
            raise NotFittedError(
                "This SSVEP_TRCA instance is not fitted yet. "
                "Call 'fit' with appropriate arguments before using this method."
            )

        corr_array = _fb_corr_scores(
            X,
            self.sfreq_,
            self.n_fbands,
            self.n_classes,
            self.peaks_,
            self.one_hot_,
            self.templates_,
            self.weights_,
            self.is_ensemble,
        )
        normalized_coefs = np.asarray(self.fb_coefs) / np.sum(self.fb_coefs)
        rhos = np.tensordot(corr_array, normalized_coefs, axes=([1], [0]))
        return _normalize_score_matrix(rhos)


def _whitening(X):
    """Utility function to whiten EEG signal.

    Parameters
    ----------
    X : numpy.ndarray
        EEG signal data, of shape ``(n_channels, n_samples)`` or
        ``(n_trials, n_channels, n_samples)``.
    """
    if X.ndim == 3:
        X_white = X - np.mean(X, axis=2, keepdims=True)
        C = covariances(X_white, estimator="sch")
        eig_val, eig_vec = np.linalg.eigh(C)
        V = (np.abs(eig_val) ** -0.5)[:, :, np.newaxis] * np.swapaxes(eig_vec, 1, 2)
        return V @ X_white

    n_channels, n_samples = X.shape
    X_white = X - np.mean(X, axis=1, keepdims=True)
    C = covariances(X_white.reshape((1, n_channels, n_samples)), estimator="sch")[
        0
    ]  # Shrunk covariance matrix
    eig_val, eig_vec = linalg.eigh(C)
    V = (np.abs(eig_val) ** -0.5)[:, np.newaxis] * eig_vec.T
    return V @ X_white


class SSVEP_MsetCCA_R(SSVEP_CCA):
    """Multiset CCA with sinusoidal references for SSVEP detection.

    Learn a separate spatial projection for each calibration trial. As in
    `MetaBCI MsetCCAR <https://github.com/TBC-TJU/MetaBCI/blob/83a9fe4e94583e43a5d93274dc3fd041f076523c/metabci/brainda/algorithms/decomposition/cca.py#L1550>`_,
    compare test trials with the resulting class templates by CCA.

    Parameters
    ----------
    n_harmonics : int
        Number of harmonics per stimulus frequency. Defaults to 3.
    freq_map : dict or None
        Mapping from labels to frequencies in Hz, as in :class:`SSVEP_CCA`.
    """

    def __init__(self, n_harmonics=3, freq_map=None):
        super().__init__(n_harmonics=n_harmonics, freq_map=freq_map)

    def fit(self, X, y, sample_weight=None):
        """Replace the harmonic references with multiset templates."""
        super().fit(X, y, sample_weight)
        data = X.get_data(copy=False)
        y = np.asarray(y)
        for label, ref in self.Yf.items():
            trials = data[y == label]
            if len(trials) < 2:
                raise ValueError("MsetCCA-R requires at least two trials per class")
            trials -= trials.mean(axis=-1, keepdims=True)
            # Whiten each trial separately. The thin SVD avoids a block
            # eigenproblem with one row per channel per trial.
            basis = np.hstack([linalg.orth(trial.T, rcond=1e-12) for trial in trials])
            harmonics = linalg.orth(
                (ref - ref.mean(axis=1, keepdims=True)).T, rcond=1e-12
            )
            filters = linalg.orth(basis.T @ harmonics, rcond=1e-12)
            if not filters.size:
                raise ValueError(f"No reference signal for class {label!r}")
            # shortcut: template rank capped at n_channels; expose n_filters if sub-channel control is requested.
            self.Yf[label] = filters[:, : trials.shape[1]].T @ basis.T
        return self


class SSVEP_MsetCCA(ClassifierMixin, BaseEstimator):
    """Multi-set Canonical Correlation Analysis (MsetCCA) for SSVEP detection [1]_.

    MsetCCA learns optimal reference signals from training data rather than using
    predefined sinusoidal references as in standard CCA. It maximizes the correlation
    among canonical variates from multiple sets of EEG trials recorded at the same
    stimulus frequency, extracting common SSVEP features.

    **Mathematical Formulation**

    Given :math:`N_t` training trials :math:`\\mathbf{X}_{n,h} \\in \\mathbb{R}^{N_c \\times N_s}`
    for stimulus frequency :math:`f_n`, MsetCCA finds spatial filters
    :math:`\\mathbf{w}_1, ..., \\mathbf{w}_{N_t}` that maximize inter-trial correlation.

    **MAXVAR Objective Function**

    The optimization problem maximizes the sum of pairwise covariances across trials
    subject to a variance constraint:

    .. math::

        \\tilde{\\mathbf{w}}_{n,1}, ..., \\tilde{\\mathbf{w}}_{n,N_t} =
        \\arg\\max_{\\mathbf{w}_1, ..., \\mathbf{w}_{N_t}}
        \\sum_{h_1 \\neq h_2}^{N_t} \\mathbf{w}_{h_1}^T \\mathbf{X}_{n,h_1}
        \\mathbf{X}_{n,h_2}^T \\mathbf{w}_{h_2}

    subject to:

    .. math::

        \\frac{1}{N_t} \\sum_{h=1}^{N_t} \\mathbf{w}_h^T \\mathbf{X}_{n,h}
        \\mathbf{X}_{n,h}^T \\mathbf{w}_h = 1

    **Generalized Eigenvalue Problem**

    The optimization transforms into a generalized eigenvalue problem. Let
    :math:`\\mathbf{Y}_n` be the concatenation of whitened trials stacked as
    :math:`[\\mathbf{X}_{n,1}; \\mathbf{X}_{n,2}; ...; \\mathbf{X}_{n,N_t}]`:

    .. math::

        (\\mathbf{R}_n - \\mathbf{S}_n) \\mathbf{w} = \\lambda \\mathbf{S}_n \\mathbf{w}

    where:

    - :math:`\\mathbf{R}_n = \\mathbf{Y}_n \\mathbf{Y}_n^T` is the total covariance matrix
    - :math:`\\mathbf{S}_n` is the block-diagonal matrix containing within-trial covariances

    The eigenvectors corresponding to the largest eigenvalues give the optimal
    spatial filters.

    **Whitening Preprocessing**

    Before solving the eigenvalue problem, each trial is whitened using:

    .. math::

        \\tilde{\\mathbf{X}} = \\mathbf{V} \\mathbf{X}, \\quad
        \\mathbf{V} = \\mathbf{\\Lambda}^{-1/2} \\mathbf{U}^T

    where :math:`\\mathbf{U} \\mathbf{\\Lambda} \\mathbf{U}^T` is the eigendecomposition
    of the covariance matrix of :math:`\\mathbf{X}`.

    **Reference Signal (Template) Construction**

    For each stimulus frequency :math:`f_n`, the optimized reference signal is
    the **average** of spatially filtered training trials:

    .. math::

        \\mathbf{Y}_n^{\\text{ref}} = \\frac{1}{N_t} \\sum_{h=1}^{N_t}
        \\mathbf{W}_h^T \\tilde{\\mathbf{X}}_{n,h}

    where :math:`\\mathbf{W}_h` contains the spatial filters for trial :math:`h`.

    **Classification Rule**

    For a test signal :math:`\\mathbf{X}`, CCA is computed between the test data
    and each reference signal :math:`\\mathbf{Y}_n^{\\text{ref}}`:

    .. math::

        \\rho_n = \\max_{\\mathbf{w}_x, \\mathbf{w}_y}
        \\text{corr}(\\mathbf{X}^T \\mathbf{w}_x,
        (\\mathbf{Y}_n^{\\text{ref}})^T \\mathbf{w}_y)

    The predicted class is: :math:`\\hat{f} = \\arg\\max_n \\rho_n`

    Parameters
    ----------
    n_filters : int
        Number of spatial filters (eigenvectors) to extract from the MAXVAR
        solution. Corresponds to the dimensionality of the learned reference signals.
        Higher values may capture more variance but risk overfitting.
        Defaults to ``1``.

    n_jobs : int
        Number of parallel jobs for whitening computation.
        Use ``-1`` to use all available cores. Defaults to ``1``.

    Attributes
    ----------
    classes_ : numpy.ndarray
        Class labels in the same label space as ``y``,
        of shape ``(n_classes,)``.
    freqs_ : list of str
        List of stimulus frequency labels from training data.
    one_hot_ : dict
        Mapping from class labels to class indices.
    le_ : :class:`sklearn.preprocessing.LabelEncoder`
        Fitted label encoder for frequency strings.
    Ym : dict
        Dictionary mapping encoded class labels to optimized reference signals
        :math:`\\mathbf{Y}_n^{\\text{ref}}` of shape ``(n_filters, n_times)``.

    References
    ----------
    .. [1] Zhang, Y., Zhou, G., Jin, J., Wang, X., and Cichocki, A. (2014).
           Frequency recognition in SSVEP-based BCI using multiset canonical
           correlation analysis. International Journal of Neural Systems,
           24(04), 1450013.
           https://doi.org/10.1142/S0129065714500130

    See Also
    --------
    SSVEP_CCA : Standard CCA using sinusoidal references.
    SSVEP_TRCA : Task-related component analysis for SSVEP.

    Notes
    -----
    .. versionadded:: 0.5.0

    .. versionchanged:: 1.1.1
       Fixed label encoding to match paradigm output. Fixed template computation
       to use averaging instead of concatenation, matching the original algorithm.
    """

    def __init__(self, n_filters=1, n_jobs=1):
        self.n_jobs = n_jobs
        self.n_filters = n_filters
        self.cca = CCA(n_components=1)
        self.freqs_, self.le_, self.classes_ = [], None, None
        self.one_hot_, self.one_inv_, self.Ym = {}, {}, {}

    def fit(self, X, y, sample_weight=None):
        """Compute the optimized reference signal at each stimulus frequency.

        Parameters
        ----------
        X : :class:`mne.Epochs`
            The training data as MNE Epochs object.

        y : numpy.ndarray
            The target labels for each trial, of shape ``(n_trials,)``.

        Returns
        -------
        self : ``SSVEP_MsetCCA``
            Instance of classifier.
        """
        if not isinstance(X, BaseEpochs):
            raise ValueError("X should be an MNE Epochs object.")

        # Use unique labels from y for LabelEncoder to match the labels
        # passed by the paradigm, not the Epochs event_id keys
        y = np.asarray(y)
        self.freqs_ = list(np.unique(y))
        self.classes_ = np.array(
            self.freqs_, dtype=y.dtype if y.dtype != object else object
        )
        self.le_ = LabelEncoder().fit(self.freqs_)
        self.one_hot_, self.one_inv_, self.Ym = {}, {}, {}
        for class_idx, class_label in enumerate(self.classes_):
            self.one_hot_[class_label] = class_idx
            self.one_inv_[class_idx] = class_label

        n_channels, n_times = X.info["nchan"], len(X.times)

        # Process each class separately according to MsetCCA algorithm
        # Reference: Zhang et al. 2014, "Frequency recognition in SSVEP-based BCI
        # using multiset canonical correlation analysis"
        for class_label, class_idx in self.one_hot_.items():
            # Get trials for this class
            class_mask = y == class_label
            X_class = X[class_mask].get_data(copy=False)
            n_trials_class = X_class.shape[0]

            if n_trials_class < 2:
                raise ValueError(
                    f"Class {class_label!r} has only {n_trials_class} trial(s). "
                    "MsetCCA requires at least 2 trials per class."
                )

            # Whiten signals for this class
            if self.n_jobs == 1:
                X_white = _whitening(X_class)
            else:
                X_white = np.array(
                    Parallel(n_jobs=self.n_jobs)(
                        delayed(_whitening)(X_i) for X_i in X_class
                    )
                )

            # Stack whitened trials: shape (n_channels * n_trials_class, n_times)
            Y = X_white.reshape(n_trials_class * n_channels, n_times)

            # Compute R (total covariance) and S (within-trial block diagonal)
            R = Y @ Y.T
            S = np.zeros_like(R)
            for t_idx in range(n_trials_class):
                sl = slice(t_idx * n_channels, (t_idx + 1) * n_channels)
                S[sl, sl] = R[sl, sl]

            # Solve generalized eigenvalue problem: (R - S) w = lambda * S * w
            # This finds spatial filters that maximize between-trial correlation
            try:
                _, tempW = linalg.eigh(
                    R - S,
                    S,
                    subset_by_index=[R.shape[0] - self.n_filters, R.shape[0] - 1],
                )
            except linalg.LinAlgError:
                # Fall back to standard eigenvalue decomposition if generalized fails
                eigenvalues, tempW = linalg.eigh(R - S)
                tempW = tempW[:, -self.n_filters :]

            # Reshape to get per-trial filters: (n_trials_class, n_channels, n_filters)
            W = np.reshape(tempW, (n_trials_class, n_channels, self.n_filters))

            # Normalize filters
            W = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-10)

            # Apply spatial filters to get filtered signals
            # Z shape: (n_trials_class, n_filters, n_times)
            Z = np.einsum("tcf,tcs->tfs", W, X_white)

            # Compute template as the MEAN of filtered trials (not concatenation)
            # This is the key difference from the previous implementation
            # Ym shape: (n_filters, n_times)
            self.Ym[class_idx] = np.mean(Z, axis=0)

        return self

    def predict(self, X):
        """Predict is made by taking the maximum correlation coefficient.

        Parameters
        ----------
        X : :class:`mne.Epochs`
            The data to predict as MNE Epochs object.

        Returns
        -------
        y : list of int
            Predicted labels.
        """

        # Check is fit had been called
        check_is_fitted(self, ["classes_", "one_hot_", "Ym", "freqs_", "le_"])
        if self.classes_ is None:
            raise NotFittedError(
                "This SSVEP_MsetCCA instance is not fitted yet. "
                "Call 'fit' with appropriate arguments before using this method."
            )

        class_indices = np.arange(len(self.classes_))
        scores = _cca_scores_from_trials(X, class_indices, self.Ym, whiten=True)
        return _predict_labels_from_scores(scores, self.classes_)

    def predict_proba(self, X):
        """Probability could be computed from the correlation coefficient.

        Parameters
        ----------
        X : :class:`mne.Epochs`
            The data to predict as MNE Epochs object.

        Returns
        -------
        P : numpy.ndarray
            Probability of each class for each trial,
            of shape ``(n_trials, n_classes)``.
        """

        # Check is fit had been called
        check_is_fitted(self, ["classes_", "one_hot_", "Ym", "freqs_", "le_"])
        if self.classes_ is None:
            raise NotFittedError(
                "This SSVEP_MsetCCA instance is not fitted yet. "
                "Call 'fit' with appropriate arguments before using this method."
            )

        class_indices = np.arange(len(self.classes_))
        scores = _cca_scores_from_trials(X, class_indices, self.Ym, whiten=True)
        return _normalize_score_matrix(scores)


class SSVEP_MSI(SSVEP_CCA):
    """Multivariate synchronization index for SSVEP recognition [1]_.

    Compare EEG with each sinusoidal reference using the normalized entropy
    of the joint covariance after whitening EEG and references separately.
    All canonical correlations between independent directions enter the score.

    Parameters
    ----------
    n_harmonics : int
        Number of harmonics per frequency. Defaults to 3.
    freq_map : dict or None
        Mapping from labels to stimulus frequencies in Hz. By default,
        infer frequencies as in :class:`SSVEP_CCA`.

    References
    ----------
    .. [1] Zhang et al. (2014). Multivariate synchronization index for
           frequency recognition of SSVEP-based brain–computer interface.
           https://doi.org/10.1016/j.jneumeth.2013.07.018
    """

    def __init__(self, n_harmonics=3, freq_map=None):
        super().__init__(n_harmonics=n_harmonics, freq_map=freq_map)

    def fit(self, X, y, sample_weight=None):
        """Build harmonic references from MNE epochs and frequency labels."""
        super().fit(X, y, sample_weight)
        refs = [
            linalg.orth(
                (self.Yf[cls] - self.Yf[cls].mean(axis=1, keepdims=True)).T, rcond=1e-12
            )
            for cls in self.classes_
        ]
        if any(not ref.size for ref in refs):
            raise ValueError("MSI requires a nonconstant reference for every class")
        self._refs = refs
        return self

    def _scores(self, X):
        check_is_fitted(self, "_refs")

        def score(trial):
            basis = linalg.orth(
                (trial - trial.mean(axis=1, keepdims=True)).T, rcond=1e-12
            )
            scores = []
            for ref in self._refs:
                # Eigenvalues are 1 ± s. Unpaired directions contribute log(1) = 0.
                s = np.minimum(linalg.svdvals(basis.T @ ref), 1)
                d = basis.shape[1] + ref.shape[1]
                values = np.concatenate((1 + s, 1 - s))
                scores.append(
                    xlogy(values, values).sum() / (d * np.log(d)) if s.size else 0
                )
            return scores

        return _score_matrix_from_trials(X, self.classes_, score)

    def predict(self, X):
        """Predict the label with maximum synchronization."""
        return _predict_labels_from_scores(self._scores(X), self.classes_)

    def predict_proba(self, X):
        """Normalize synchronization scores across classes."""
        return _normalize_score_matrix(self._scores(X))


class SSVEP_itCCA(ClassifierMixin, BaseEstimator):
    """Individual Template CCA (itCCA) for SSVEP detection [1]_.

    itCCA replaces the sinusoidal reference signals used in standard CCA with
    individual templates computed by averaging training trials for each stimulus
    frequency. This captures subject-specific SSVEP morphology that sinusoidal
    references cannot model.

    **Mathematical Formulation**

    For each stimulus frequency :math:`f_n`, the individual template is computed
    as the average across all :math:`N_t` training trials:

    .. math::

        \\bar{\\mathbf{X}}_n = \\frac{1}{N_t} \\sum_{h=1}^{N_t} \\mathbf{X}_n^{(h)}

    For a test signal :math:`\\mathbf{X}`, CCA is computed between the test data
    and each individual template :math:`\\bar{\\mathbf{X}}_n`:

    .. math::

        \\rho_n = \\max_{\\mathbf{w}_x, \\mathbf{w}_y}
        \\text{corr}(\\mathbf{X}^T \\mathbf{w}_x,
        \\bar{\\mathbf{X}}_n^T \\mathbf{w}_y)

    **Classification Rule**

    .. math::

        \\hat{f} = \\arg\\max_{n} \\rho_n

    Attributes
    ----------
    classes_ : numpy.ndarray
        Class labels in the same label space as ``y``,
        of shape ``(n_classes,)``.
    freqs_ : list of str
        List of stimulus frequencies from training data.
    one_hot_ : dict
        Mapping from class labels to class indices.
    le_ : :class:`sklearn.preprocessing.LabelEncoder`
        Fitted label encoder.
    templates_ : dict
        Dictionary mapping frequency strings to averaged templates,
        each of shape ``(n_channels, n_times)``.

    References
    ----------
    .. [1] Nakanishi, M., Wang, Y., Wang, Y.-T., Mitsukura, Y., & Jung, T.-P.
           (2014). A high-speed brain speller using steady-state visual evoked
           potentials. International Journal of Neural Systems, 24(06), 1450019.
           https://doi.org/10.1142/S0129065714500191

    Notes
    -----
    .. versionadded:: 1.2.0
    """

    def __init__(self):
        self.cca = CCA(n_components=1)
        self.classes_ = []
        self.one_hot_ = {}
        self.templates_ = {}
        self._le, self._freqs = None, []

    def fit(self, X, y, sample_weight=None):
        """Compute individual templates by averaging trials per class.

        Parameters
        ----------
        X : :class:`mne.Epochs`
            Training data as MNE Epochs object.
        y : numpy.ndarray
            Label vector with frequency strings for each trial,
            of shape ``(n_trials,)``.
        sample_weight : Unused
            Only for compatibility with scikit-learn.

        Returns
        -------
        self : SSVEP_itCCA
            Fitted instance.
        """
        if not isinstance(X, BaseEpochs):
            raise ValueError("X should be an MNE Epochs object.")

        y = np.array(y)
        self.freqs_ = list(np.unique(y))
        self.classes_ = np.array(
            self.freqs_, dtype=y.dtype if y.dtype != object else object
        )
        self.le_ = LabelEncoder().fit(self.freqs_)
        self.one_hot_ = {label: idx for idx, label in enumerate(self.classes_)}
        self.templates_ = {}

        X_data = X.get_data(copy=False)
        for class_label in self.classes_:
            mask = y == class_label
            self.templates_[class_label] = np.mean(X_data[mask], axis=0)

        return self

    def predict(self, X):
        """Predict class labels for test data.

        Parameters
        ----------
        X : :class:`mne.Epochs`
            Test data as MNE Epochs object.

        Returns
        -------
        y : list of int
            Predicted labels.
        """
        check_is_fitted(self, ["freqs_", "classes_", "one_hot_", "le_", "templates_"])
        scores = _cca_scores_from_trials(X, self.classes_, self.templates_)
        return _predict_labels_from_scores(scores, self.classes_)

    def predict_proba(self, X):
        """Predict class probabilities from correlation coefficients.

        Parameters
        ----------
        X : :class:`mne.Epochs`
            Test data as MNE Epochs object.

        Returns
        -------
        P : numpy.ndarray
            Probability of each class for each trial,
            of shape ``(n_trials, n_classes)``.
        """
        check_is_fitted(self, ["freqs_", "classes_", "one_hot_", "le_", "templates_"])
        scores = _cca_scores_from_trials(X, self.classes_, self.templates_)
        return _normalize_score_matrix(scores)


class SSVEP_ttCCA(SSVEP_CCA):
    """Transfer template CCA for cross-subject SSVEP detection [1]_.

    Average templates equally across training subjects, using the
    ``subject`` column in the epochs metadata. Hold out the target subject
    before fitting. The three signed squared correlations correspond to
    the first, third and fourth terms of :class:`SSVEP_eCCA`.

    Parameters
    ----------
    n_harmonics : int
        Number of harmonics per stimulus frequency. Defaults to 3.
    freq_map : dict or None
        Mapping from labels to frequencies in Hz, as in :class:`SSVEP_CCA`.

    References
    ----------
    .. [1] Yuan et al. (2015). Enhancing performances of SSVEP-based
           brain–computer interfaces via exploiting inter-subject information.
           https://doi.org/10.1088/1741-2560/12/4/046006
    """

    def __init__(self, n_harmonics=3, freq_map=None):
        super().__init__(n_harmonics=n_harmonics, freq_map=freq_map)

    def fit(self, X, y, sample_weight=None):
        """Fit one template per frequency using only the source subjects."""
        y = np.asarray(y)
        if len(y) != len(X):
            raise ValueError(f"Length of y ({len(y)}) must match X ({len(X)})")
        super().fit(X, y, sample_weight)
        if (
            X.metadata is None
            or "subject" not in X.metadata
            or X.metadata.subject.isna().any()
        ):
            raise ValueError("ttCCA requires subject metadata for every epoch")
        subjects = X.metadata.subject.to_numpy()
        data = X.get_data(copy=False)
        self.templates_, self.w_template_ = {}, {}
        for label, ref in self.Yf.items():
            mask = y == label
            _, ids, counts = np.unique(
                subjects[mask], return_inverse=True, return_counts=True
            )
            template = np.average(data[mask], axis=0, weights=1 / counts[ids])
            self.templates_[label] = template
            centered = (template - template.mean(axis=1, keepdims=True)).T
            basis = _cca_qr_basis(template.T)
            reference = _cca_qr_basis(ref.T)
            if basis is None or reference is None:
                raise ValueError(f"No signal for class {label!r}")
            _, self.w_template_[label] = _cca_corr_and_x_weight(
                centered, basis, basis.T @ centered, slice(None), reference
            )
        return self

    def _scores(self, X):
        check_is_fitted(self, "templates_")
        return _ecca_scores_from_trials(
            X, self.classes_, self.templates_, self.Yf, self.w_template_, transfer=True
        )

    def predict(self, X):
        """Predict the label with the highest transfer score."""
        return _predict_labels_from_scores(self._scores(X), self.classes_)

    def predict_proba(self, X):
        """Normalize transfer scores across classes."""
        return _normalize_score_matrix(self._scores(X))


class SSVEP_eCCA(ClassifierMixin, BaseEstimator):
    """Extended CCA (eCCA) for SSVEP detection [1]_.

    Extended CCA combines standard CCA with individual template CCA through a
    multi-feature fusion approach. It computes four correlation features that
    capture complementary information from both sinusoidal references and
    data-driven templates.

    **Mathematical Formulation**

    For each test signal :math:`\\mathbf{X}` and stimulus class :math:`n`,
    four correlation features are computed:

    .. math::

        r_1 &= \\rho(\\text{CCA}(\\mathbf{X}, \\mathbf{Y}_n)) \\\\
        r_2 &= \\rho(\\text{CCA}(\\mathbf{X}, \\bar{\\mathbf{X}}_n)) \\\\
        r_3 &= \\rho(\\mathbf{X}^T \\hat{\\mathbf{w}}_{xn},
               \\bar{\\mathbf{X}}_n^T \\hat{\\mathbf{w}}_{xn}) \\\\
        r_4 &= \\rho(\\mathbf{X}^T \\tilde{\\mathbf{w}}_{xn},
               \\bar{\\mathbf{X}}_n^T \\tilde{\\mathbf{w}}_{xn})

    where:

    - :math:`\\mathbf{Y}_n` is the sinusoidal reference for frequency :math:`f_n`
    - :math:`\\bar{\\mathbf{X}}_n` is the averaged individual template
    - :math:`\\hat{\\mathbf{w}}_{xn}` is the spatial filter from
      :math:`\\text{CCA}(\\mathbf{X}, \\mathbf{Y}_n)`
    - :math:`\\tilde{\\mathbf{w}}_{xn}` is the spatial filter from
      :math:`\\text{CCA}(\\bar{\\mathbf{X}}_n, \\mathbf{Y}_n)`

    **Classification Rule**

    Features are fused using signed squared correlation:

    .. math::

        \\rho_n = \\sum_{l=1}^{4} \\text{sign}(r_l) \\cdot r_l^2

    The predicted class is: :math:`\\hat{f} = \\arg\\max_n \\rho_n`

    Parameters
    ----------
    n_harmonics : int
        Number of harmonics for sinusoidal reference signal generation.
        Defaults to ``3``.
    freq_map : dict or None
        Optional explicit mapping ``{class_label: stimulus_frequency_hz}``.
        If None, use numeric stimulus labels. Encoded classes require frequency
        names in ``X.event_id`` distinct from the trigger codes.
        Defaults to ``None``.

    Attributes
    ----------
    classes_ : numpy.ndarray
        Class labels in the same label space as ``y``,
        of shape ``(n_classes,)``.
    freqs_ : list of str
        Stimulus frequencies from training data.
    one_hot_ : dict
        Mapping from class labels to class indices.
    le_ : :class:`sklearn.preprocessing.LabelEncoder`
        Fitted label encoder.
    slen_ : float
        Signal length in seconds.
    templates_ : dict
        Averaged individual templates per frequency.
    Yf : dict
        Sinusoidal reference signals per frequency.
    w_template_ : dict
        Spatial filters from CCA(template, sinusoidal reference).

    References
    ----------
    .. [1] Chen, X., Wang, Y., Gao, S., Jung, T.-P., & Gao, X. (2015).
           Filter bank canonical correlation analysis for implementing a
           high-speed SSVEP-based brain-computer interface.
           PLOS ONE, 10(12), e0140703.
           https://doi.org/10.1371/journal.pone.0140703

    Notes
    -----
    .. versionadded:: 1.2.0
    """

    def __init__(self, n_harmonics=3, freq_map=None):
        self.n_harmonics = n_harmonics
        self.freq_map = freq_map
        self.cca = CCA(n_components=1)
        self.classes_ = []
        self.one_hot_ = {}
        self.class_freqs_ = {}
        self.templates_ = {}
        self.Yf = {}
        self.w_template_ = {}

    def fit(self, X, y, sample_weight=None):
        """Compute individual templates, sinusoidal references, and spatial filters.

        Parameters
        ----------
        X : :class:`mne.Epochs`
            Training data as MNE Epochs object.
        y : numpy.ndarray
            Label vector with frequency strings for each trial,
            of shape ``(n_trials,)``.
        sample_weight : Unused
            Only for compatibility with scikit-learn.

        Returns
        -------
        self : SSVEP_eCCA
            Fitted instance.
        """
        if not isinstance(X, BaseEpochs):
            raise ValueError("X should be an MNE Epochs object.")

        y = np.array(y)
        self.slen_ = X.times[-1] - X.times[0]
        n_times = len(X.times)
        self.freqs_ = list(np.unique(y))
        self.classes_ = np.array(
            self.freqs_, dtype=y.dtype if y.dtype != object else object
        )
        self.le_ = LabelEncoder().fit(self.freqs_)
        self.one_hot_ = {label: idx for idx, label in enumerate(self.classes_)}
        self.class_freqs_ = _infer_label_frequencies(X, y, self.classes_, self.freq_map)
        self.templates_, self.Yf, self.w_template_ = {}, {}, {}

        X_data = X.get_data(copy=False)
        for class_label in self.classes_:
            # Individual template
            mask = y == class_label
            self.templates_[class_label] = np.mean(X_data[mask], axis=0)
        self.Yf = _build_sinusoidal_references(
            self.class_freqs_, self.n_harmonics, self.slen_, n_times
        )
        for class_label in self.classes_:
            # Spatial filter from CCA(template, sinusoidal reference). It is applied to
            # unscaled signals, so the channels must not be standardized here.
            cca_tmp = CCA(n_components=1, scale=False, tol=1e-10)
            cca_tmp.fit(self.templates_[class_label].T, self.Yf[class_label].T)
            self.w_template_[class_label] = cca_tmp.x_weights_

        return self

    def predict(self, X):
        """Predict class labels using 4-feature fusion.

        Parameters
        ----------
        X : :class:`mne.Epochs`
            Test data as MNE Epochs object.

        Returns
        -------
        y : list of int
            Predicted labels.
        """
        check_is_fitted(
            self,
            [
                "freqs_",
                "classes_",
                "one_hot_",
                "le_",
                "slen_",
                "templates_",
                "Yf",
                "w_template_",
                "class_freqs_",
            ],
        )
        scores = _ecca_scores_from_trials(
            X, self.classes_, self.templates_, self.Yf, self.w_template_
        )
        return _predict_labels_from_scores(scores, self.classes_)

    def predict_proba(self, X):
        """Predict class probabilities from fused correlation features.

        Parameters
        ----------
        X : :class:`mne.Epochs`
            Test data as MNE Epochs object.

        Returns
        -------
        P : numpy.ndarray
            Probability of each class for each trial,
            of shape ``(n_trials, n_classes)``.
        """
        check_is_fitted(
            self,
            [
                "freqs_",
                "classes_",
                "one_hot_",
                "le_",
                "slen_",
                "templates_",
                "Yf",
                "w_template_",
                "class_freqs_",
            ],
        )
        scores = _ecca_scores_from_trials(
            X, self.classes_, self.templates_, self.Yf, self.w_template_
        )
        return _normalize_score_matrix(scores)


class SSVEP_TRCA_R(ClassifierMixin, BaseEstimator):
    """TRCA with sinusoidal references (TRCA-R) for SSVEP detection [1]_.

    For each class, maximize the power of the summed trials projected onto
    the reference harmonics relative to the total power of the individual
    trials. Correlate filtered test trials with the unprojected templates.

    Parameters
    ----------
    n_fbands : int
        Number of sub-bands for the filter bank decomposition.
        Defaults to ``5``.
    n_harmonics : int
        Number of harmonics for sinusoidal reference generation.
        Defaults to ``3``.
    is_ensemble : bool
        If True, use ensemble TRCA with combined spatial filters.
        Defaults to ``True``.
    method, estimator : str
        Retained for compatibility. TRCA-R uses empirical covariance.
    freq_map : dict or None
        Optional explicit mapping ``{class_label: stimulus_frequency_hz}``.
        Defaults to ``None``.

    Attributes
    ----------
    classes_ : numpy.ndarray
        Encoded class labels, of shape ``(n_classes,)``.
    templates_ : numpy.ndarray
        Average templates for each class and sub-band,
        of shape ``(n_classes, n_fbands, n_channels, n_samples)``.
    weights_ : numpy.ndarray
        Spatial filter weights for each sub-band and class,
        of shape ``(n_fbands, n_classes, n_channels)``.

    References
    ----------
    .. [1] Wong, C. M., et al. (2020). Spatial filtering in SSVEP-based BCIs:
           unified framework and new improvements. IEEE Transactions on Biomedical
           Engineering, 67(11), 3057-3072.
           https://doi.org/10.1109/TBME.2020.2975552

    Notes
    -----
    .. versionadded:: 1.2.0
    """

    def __init__(
        self,
        n_fbands=5,
        n_harmonics=3,
        is_ensemble=True,
        method="original",
        estimator="scm",
        freq_map=None,
    ):
        self.n_fbands = n_fbands
        self.n_harmonics = n_harmonics
        self.is_ensemble = is_ensemble
        self.method = method
        self.estimator = estimator
        self.freq_map = freq_map
        self.fb_coefs = _fb_weights(self.n_fbands)
        self.one_hot_, self.one_inv_ = {}, {}
        self.sfreq_, self.freqs_, self.peaks_ = None, None, None
        self.le_, self.classes_, self.n_classes = None, None, None
        self.templates_, self.weights_ = None, None

    def fit(self, X, y):
        """Extract spatial filters and templates with reference projection.

        Parameters
        ----------
        X : :class:`mne.Epochs`
            Training data as MNE Epochs object.
        y : numpy.ndarray
            Label vector with frequency strings for each trial,
            of shape ``(n_trials,)``.

        Returns
        -------
        self : SSVEP_TRCA_R
            Fitted instance.
        """
        if not isinstance(X, BaseEpochs):
            raise ValueError("X should be an MNE Epochs object.")

        if self.method != "original" or self.estimator != "scm":
            warnings.warn(
                "SSVEP_TRCA_R always uses empirical covariance; "
                "'method' and 'estimator' are ignored and kept only for compatibility.",
                UserWarning,
                stacklevel=2,
            )
        y = np.array(y)
        n_channels, n_samples = X.info["nchan"], len(X.times)
        self.sfreq_ = X.info["sfreq"]
        self.freqs_ = list(np.unique(y))
        self.fb_coefs = _fb_weights(self.n_fbands)
        self.le_ = LabelEncoder().fit(self.freqs_)
        frequencies = _infer_label_frequencies(X, y, self.freqs_, self.freq_map)
        self.peaks_ = np.array(list(frequencies.values()))
        self.classes_ = np.asarray(self.freqs_)
        self.n_classes = len(self.classes_)
        self.one_hot_, self.one_inv_ = {}, {}
        for k, i in enumerate(self.freqs_):
            self.one_hot_[i] = k
            self.one_inv_[k] = i

        self.templates_ = np.zeros((self.n_classes, self.n_fbands, n_channels, n_samples))
        self.weights_ = np.zeros((self.n_fbands, self.n_classes, n_channels))

        X_data = X.get_data(copy=False)
        references = _build_sinusoidal_references(
            frequencies, self.n_harmonics, X.times[-1] - X.times[0], n_samples
        )
        bases = [
            linalg.orth(
                (references[label] - references[label].mean(axis=1, keepdims=True)).T,
                rcond=1e-12,
            )
            for label in self.classes_
        ]
        if any(not basis.size for basis in bases):
            raise ValueError("TRCA-R requires a nonconstant reference for every class")
        for band in range(self.n_fbands):
            filtered = filterbank(X_data, self.sfreq_, band, self.peaks_)
            for k, label in enumerate(self.classes_):
                trials = filtered[y == label]
                trials -= trials.mean(axis=-1, keepdims=True)
                self.templates_[k, band] = trials.mean(axis=0)
                # Only the numerator uses the reference subspace.
                projected = trials.sum(axis=0) @ bases[k]
                Q = np.einsum("tcs,tds->cd", trials, trials)
                w = _reproducibility_filters(projected @ projected.T, Q)[:, 0]
                # Unit pooled power keeps ensemble filters on the same scale.
                power = w @ Q @ w
                self.weights_[band, k] = w / np.sqrt(power) if power > 0 else w

        return self

    def _scores(self, X):
        check_is_fitted(
            self,
            [
                "classes_",
                "n_classes",
                "peaks_",
                "one_hot_",
                "one_inv_",
                "freqs_",
                "le_",
                "sfreq_",
            ],
        )
        if self.n_classes is None:
            raise NotFittedError(
                "This SSVEP_TRCA_R instance is not fitted yet. "
                "Call 'fit' with appropriate arguments before using this method."
            )

        corr_array = _fb_corr_scores(
            X,
            self.sfreq_,
            self.n_fbands,
            self.n_classes,
            self.peaks_,
            self.one_hot_,
            self.templates_,
            self.weights_,
            self.is_ensemble,
            center=True,
        )
        return np.average(corr_array, axis=1, weights=self.fb_coefs)

    def predict(self, X):
        """Predict class labels.

        Parameters
        ----------
        X : :class:`mne.Epochs`
            Test data as MNE Epochs object.

        Returns
        -------
        y_pred : list of int
            Predicted labels.
        """
        return _predict_labels_from_scores(self._scores(X), self.classes_)

    def predict_proba(self, X):
        """Predict class probabilities.

        Parameters
        ----------
        X : :class:`mne.Epochs`
            Test data as MNE Epochs object.

        Returns
        -------
        y_pred : numpy.ndarray
            Probabilities per class, of shape ``(n_trials, n_classes)``.
        """
        return _normalize_score_matrix(self._scores(X))


class SSVEP_SSCOR(ClassifierMixin, BaseEstimator):
    """Sum of Squared Correlations (SSCOR) for SSVEP detection [1]_.

    SSCOR maximizes the sum of squared inter-trial correlations rather than
    raw covariances (as in TRCA). By normalizing each trial before computing
    the inter-trial covariance matrix, SSCOR directly optimizes the correlation
    metric used at prediction time.

    **Mathematical Formulation**

    For each stimulus frequency, SSCOR finds spatial filter :math:`\\mathbf{w}` that
    maximizes:

    .. math::

        \\hat{\\mathbf{w}} = \\arg\\max_{\\mathbf{w}}
        \\sum_{h_1 \\neq h_2} \\text{corr}(\\mathbf{w}^T \\mathbf{X}^{(h_1)},
        \\mathbf{w}^T \\mathbf{X}^{(h_2)})^2

    This is solved as a generalized eigenvalue problem with normalized
    (variance-unit) covariance matrices instead of raw covariance.

    Parameters
    ----------
    n_fbands : int
        Number of sub-bands for filter bank decomposition.
        Defaults to ``5``.
    is_ensemble : bool
        If True, use ensemble approach combining spatial filters from all classes.
        Defaults to ``True``.
    estimator : str
        Covariance estimator: 'scm', 'lwf', 'oas', or 'schaefer'.
        Defaults to ``'scm'``.

    Attributes
    ----------
    classes_ : numpy.ndarray
        Encoded class labels, of shape ``(n_classes,)``.
    templates_ : numpy.ndarray
        Average templates,
        of shape ``(n_classes, n_fbands, n_channels, n_samples)``.
    weights_ : numpy.ndarray
        Spatial filter weights,
        of shape ``(n_fbands, n_classes, n_channels)``.

    References
    ----------
    .. [1] Kumar, G. K. & Reddy, M. R. (2019). Designing a sum of squared
           correlations framework for enhancing SSVEP-based BCIs. IEEE
           Transactions on Neural Systems and Rehabilitation Engineering,
           27(10), 2044-2050.
           https://doi.org/10.1109/TNSRE.2019.2940946

    Notes
    -----
    .. versionadded:: 1.2.0
    """

    def __init__(self, n_fbands=5, is_ensemble=True, estimator="scm"):
        self.n_fbands = n_fbands
        self.is_ensemble = is_ensemble
        self.estimator = estimator
        self.fb_coefs = _fb_weights(self.n_fbands)
        self.one_hot_, self.one_inv_ = {}, {}
        self.sfreq_, self.freqs_, self.peaks_ = None, None, None
        self.le_, self.classes_, self.n_classes = None, None, None
        self.templates_, self.weights_ = None, None

    def _compute_sscor(self, data):
        """Compute SSCOR spatial filters.

        Uses normalized (correlation-based) covariance instead of raw covariance.
        Each trial is mean-centered and variance-normalized before computing S.

        Parameters
        ----------
        data : ndarray
            Input data, of shape ``(n_trials, n_channels, n_samples)``.

        Returns
        -------
        w_best : ndarray
            Best spatial filter, of shape ``(n_channels,)``.
        W : ndarray
            All spatial filters, of shape ``(n_channels, rank of Q)``.
        """
        if data.ndim == 2:
            data = data[np.newaxis, ...]

        n_trials, n_channels, n_samples = data.shape

        # Normalize each trial: mean-center and unit-variance per channel
        data_norm = data - np.mean(data, axis=-1, keepdims=True)
        norms = np.linalg.norm(data_norm, axis=-1, keepdims=True)
        norms[norms <= 1e-9 * norms.max(axis=1, keepdims=True)] = 1.0  # flat
        data_norm = data_norm / norms

        # S matrix: sum of cross-trial correlation matrices
        # Q matrix: pooled variance from already-centered normalized data
        sum_x = data_norm.sum(axis=0)
        Q = np.einsum("tcs,tds->cd", data_norm, data_norm)
        S = sum_x @ sum_x.T - Q

        W = _reproducibility_filters(S, Q)
        return W[:, 0], W

    def fit(self, X, y):
        """Extract spatial filters and templates.

        Parameters
        ----------
        X : :class:`mne.Epochs`
            Training data as MNE Epochs object.
        y : numpy.ndarray
            Label vector with frequency strings for each trial,
            of shape ``(n_trials,)``.

        Returns
        -------
        self : SSVEP_SSCOR
            Fitted instance.
        """
        if not isinstance(X, BaseEpochs):
            raise ValueError("X should be an MNE Epochs object.")

        y = np.array(y)
        n_channels, n_samples = X.info["nchan"], len(X.times)
        self.sfreq_ = X.info["sfreq"]
        self.freqs_ = list(np.unique(y))
        self.peaks_ = np.array([float(f) for f in self.freqs_])
        self.fb_coefs = _fb_weights(self.n_fbands)
        self.le_ = LabelEncoder().fit(self.freqs_)
        self.classes_ = np.asarray(self.freqs_)
        self.n_classes = len(self.classes_)
        self.one_hot_, self.one_inv_ = {}, {}
        for k, i in enumerate(self.freqs_):
            self.one_hot_[i] = k
            self.one_inv_[k] = i

        self.templates_ = np.zeros((self.n_classes, self.n_fbands, n_channels, n_samples))
        self.weights_ = np.zeros((self.n_fbands, self.n_classes, n_channels))

        X_data = X.get_data(copy=False)
        class_masks = {k: (y == freq) for freq, k in self.one_hot_.items()}
        for band_n in range(self.n_fbands):
            X_filter_all = filterbank(X_data, self.sfreq_, band_n, self.peaks_)
            for k, mask in class_masks.items():
                X_filter = X_filter_all[mask]
                w_best, _ = self._compute_sscor(X_filter)
                self.templates_[k, band_n, :, :] = np.mean(X_filter, axis=0)
                self.weights_[band_n, k, :] = w_best

        return self

    def predict(self, X):
        """Predict class labels.

        Parameters
        ----------
        X : :class:`mne.Epochs`
            Test data as MNE Epochs object.

        Returns
        -------
        y_pred : list of int
            Predicted labels.
        """
        check_is_fitted(
            self,
            [
                "classes_",
                "n_classes",
                "peaks_",
                "one_hot_",
                "one_inv_",
                "freqs_",
                "le_",
                "sfreq_",
            ],
        )
        if self.n_classes is None:
            raise NotFittedError(
                "This SSVEP_SSCOR instance is not fitted yet. "
                "Call 'fit' with appropriate arguments before using this method."
            )

        corr_array = _fb_corr_scores(
            X,
            self.sfreq_,
            self.n_fbands,
            self.n_classes,
            self.peaks_,
            self.one_hot_,
            self.templates_,
            self.weights_,
            self.is_ensemble,
        )
        rhos = np.tensordot(corr_array, self.fb_coefs, axes=([1], [0]))
        return [self.one_inv_[tau] for tau in np.argmax(rhos, axis=1)]

    def predict_proba(self, X):
        """Predict class probabilities.

        Parameters
        ----------
        X : :class:`mne.Epochs`
            Test data as MNE Epochs object.

        Returns
        -------
        y_pred : numpy.ndarray
            Probabilities per class, of shape ``(n_trials, n_classes)``.
        """
        check_is_fitted(
            self,
            [
                "classes_",
                "n_classes",
                "peaks_",
                "one_hot_",
                "one_inv_",
                "freqs_",
                "le_",
                "sfreq_",
            ],
        )
        if self.n_classes is None:
            raise NotFittedError(
                "This SSVEP_SSCOR instance is not fitted yet. "
                "Call 'fit' with appropriate arguments before using this method."
            )

        corr_array = _fb_corr_scores(
            X,
            self.sfreq_,
            self.n_fbands,
            self.n_classes,
            self.peaks_,
            self.one_hot_,
            self.templates_,
            self.weights_,
            self.is_ensemble,
        )
        normalized_coefs = np.asarray(self.fb_coefs) / np.sum(self.fb_coefs)
        rhos = np.tensordot(corr_array, normalized_coefs, axes=([1], [0]))
        return _normalize_score_matrix(rhos)


class SSVEP_TDCA(ClassifierMixin, BaseEstimator):
    """Task Discriminant Component Analysis (TDCA) for SSVEP detection [1]_.

    TDCA is a spatio-temporal discriminant approach that learns common discriminative
    spatial filters across all stimulus classes using a Fisher-like criterion.
    Unlike TRCA which learns per-class filters, TDCA learns a shared projection
    that maximizes between-class scatter relative to within-class scatter.

    The method augments EEG data with delayed versions (temporal embedding) to
    capture temporal dynamics, then applies Fisher discriminant analysis in the
    augmented space.

    **Mathematical Formulation**

    1. **Temporal Embedding**: Each trial is augmented with delayed copies:

    .. math::

        \\tilde{\\mathbf{X}} = [\\mathbf{X}(t), \\mathbf{X}(t-1), ...,
        \\mathbf{X}(t-d+1)]

    where :math:`d` is the number of delays (``n_delay``).

    2. **Between-class scatter** :math:`\\mathbf{S}_b` and **within-class scatter**
    :math:`\\mathbf{S}_w` are computed across all classes.

    3. **Fisher criterion**: Solve :math:`\\mathbf{S}_b \\mathbf{w} = \\lambda \\mathbf{S}_w \\mathbf{w}`

    4. Top-k eigenvectors form the shared spatial filters.

    Parameters
    ----------
    n_fbands : int
        Number of sub-bands for filter bank decomposition.
        Defaults to ``5``.
    n_components : int
        Number of discriminant components to retain.
        Defaults to ``1``.
    n_delay : int
        Number of temporal delays for data augmentation.
        Defaults to ``6``.
    is_ensemble : bool
        If True, use combined filters from all sub-bands for prediction.
        Defaults to ``True``.

    Attributes
    ----------
    classes_ : numpy.ndarray
        Encoded class labels, of shape ``(n_classes,)``.
    templates_ : numpy.ndarray
        Templates in the augmented space,
        of shape ``(n_classes, n_fbands, n_channels * n_delay, n_samples_aug)``.
    weights_ : numpy.ndarray
        Shared spatial filters for each sub-band,
        of shape ``(n_fbands, n_components, n_channels * n_delay)``.

    References
    ----------
    .. [1] Liu, B., Chen, X., Li, X., Wang, Y., Gao, X., & Gao, S. (2021).
           Improving the performance of individually calibrated SSVEP-BCI by
           task-discriminant component analysis. IEEE Transactions on Neural
           Systems and Rehabilitation Engineering, 29, 1998-2007.
           https://doi.org/10.1109/TNSRE.2021.3114340

    Notes
    -----
    .. versionadded:: 1.2.0
    """

    def __init__(self, n_fbands=5, n_components=1, n_delay=6, is_ensemble=True):
        self.n_fbands = n_fbands
        self.n_components = n_components
        self.n_delay = n_delay
        self.is_ensemble = is_ensemble
        self.fb_coefs = _fb_weights(self.n_fbands)
        self.one_hot_, self.one_inv_ = {}, {}
        self.sfreq_, self.freqs_, self.peaks_ = None, None, None
        self.le_, self.classes_, self.n_classes = None, None, None
        self.templates_, self.weights_ = None, None

    def _augment_data(self, X):
        """Augment data with temporal delays.

        Parameters
        ----------
        X : numpy.ndarray
            Input data, of shape ``(..., n_channels, n_samples)``.

        Returns
        -------
        X_aug : ndarray with channels expanded by n_delay factor, samples reduced.
        """
        if X.ndim == 2:
            n_channels, n_samples = X.shape
            n_samples_aug = n_samples - self.n_delay + 1
            s0, s1 = X.strides
            view = np.lib.stride_tricks.as_strided(
                X, shape=(self.n_delay, n_channels, n_samples_aug), strides=(s1, s0, s1)
            )
            return view.reshape(n_channels * self.n_delay, n_samples_aug).copy()
        elif X.ndim == 3:
            n_trials, n_channels, n_samples = X.shape
            n_samples_aug = n_samples - self.n_delay + 1
            s0, s1, s2 = X.strides
            view = np.lib.stride_tricks.as_strided(
                X,
                shape=(n_trials, self.n_delay, n_channels, n_samples_aug),
                strides=(s0, s2, s1, s2),
            )
            return view.reshape(n_trials, n_channels * self.n_delay, n_samples_aug).copy()
        else:
            raise ValueError("X must be 2D or 3D.")

    def fit(self, X, y):
        """Learn discriminant spatial filters and class templates.

        Parameters
        ----------
        X : :class:`mne.Epochs`
            Training data as MNE Epochs object.
        y : numpy.ndarray
            Label vector with frequency strings for each trial,
            of shape ``(n_trials,)``.

        Returns
        -------
        self : SSVEP_TDCA
            Fitted instance.
        """
        if not isinstance(X, BaseEpochs):
            raise ValueError("X should be an MNE Epochs object.")

        y = np.array(y)
        n_channels, n_samples = X.info["nchan"], len(X.times)
        self.sfreq_ = X.info["sfreq"]
        self.freqs_ = list(np.unique(y))
        self.peaks_ = np.array([float(f) for f in self.freqs_])
        self.fb_coefs = _fb_weights(self.n_fbands)
        self.le_ = LabelEncoder().fit(self.freqs_)
        self.classes_ = np.asarray(self.freqs_)
        self.n_classes = len(self.classes_)
        self.one_hot_, self.one_inv_ = {}, {}
        for k, i in enumerate(self.freqs_):
            self.one_hot_[i] = k
            self.one_inv_[k] = i

        n_aug_channels = n_channels * self.n_delay
        n_samples_aug = n_samples - self.n_delay + 1

        self.templates_ = np.zeros(
            (self.n_classes, self.n_fbands, n_aug_channels, n_samples_aug)
        )
        self.weights_ = np.zeros((self.n_fbands, self.n_components, n_aug_channels))

        X_data = X.get_data(copy=False)
        class_masks = {k: (y == freq) for freq, k in self.one_hot_.items()}
        for band_n in range(self.n_fbands):
            X_filter_all = filterbank(X_data, self.sfreq_, band_n, self.peaks_)
            X_aug_all = self._augment_data(X_filter_all)

            global_mean = np.mean(X_aug_all, axis=0)
            S_b = np.zeros((n_aug_channels, n_aug_channels))
            S_w = np.zeros_like(S_b)
            for trial in X_aug_all:
                S_w += trial @ trial.T
            # Regularization relative to the mean power of the trials: epochs are
            # in volts, where a fixed value can exceed the whole scatter of the EEG.
            # Taken from the total scatter, as S_w is zero with one trial per class.
            reg = 1e-6 * np.trace(S_w) / n_aug_channels

            for k, mask in class_masks.items():
                X_aug = X_aug_all[mask]
                n_k = X_aug.shape[0]
                mean_k = np.mean(X_aug, axis=0)
                self.templates_[k, band_n, :, :] = mean_k
                diff_b = mean_k - global_mean
                S_b += n_k * (diff_b @ diff_b.T)
                S_w -= n_k * (mean_k @ mean_k.T)

            # Regularize S_w
            S_w += np.eye(n_aug_channels) * reg

            # Solve generalized eigenvalue problem
            lambdas, W = linalg.eig(S_b, S_w, left=True, right=False)
            # Take real parts and sort
            lambdas = np.real(lambdas)
            W = np.real(W)
            arr1inds = lambdas.argsort()[::-1]
            W = W[:, arr1inds]

            self.weights_[band_n, :, :] = W[:, : self.n_components].T

        return self

    def _tdca_corr_scores(self, X):
        X_data = X.get_data(copy=False) if isinstance(X, BaseEpochs) else np.asarray(X)
        if X_data.ndim == 2:
            X_data = X_data[np.newaxis, ...]
        n_trials = X_data.shape[0]
        corr_array = np.zeros((n_trials, self.n_fbands, self.n_classes))

        for band_n in range(self.n_fbands):
            X_filter = filterbank(X_data, self.sfreq_, band_n, self.peaks_)
            if X_filter.ndim == 2:
                X_filter = X_filter[np.newaxis, ...]
            X_aug = self._augment_data(X_filter)
            w = self.weights_[band_n, :, :]  # (n_components, n_aug_channels)
            X_proj = np.matmul(w, X_aug).reshape(n_trials, -1)
            X_c = X_proj - X_proj.mean(axis=1, keepdims=True)
            X_norm = np.linalg.norm(X_c, axis=1)

            for _freq, k in self.one_hot_.items():
                template = self.templates_[k, band_n, :, :]
                t_vec = (w @ template).ravel()
                t_c = t_vec - t_vec.mean()
                corr_array[:, band_n, k] = (X_c @ t_c) / (X_norm * np.linalg.norm(t_c))

        return corr_array

    def predict(self, X):
        """Predict class labels.

        Parameters
        ----------
        X : :class:`mne.Epochs`
            Test data as MNE Epochs object.

        Returns
        -------
        y_pred : list of int
            Predicted labels.
        """
        check_is_fitted(
            self,
            [
                "classes_",
                "n_classes",
                "peaks_",
                "one_hot_",
                "one_inv_",
                "freqs_",
                "le_",
                "sfreq_",
            ],
        )
        if self.n_classes is None:
            raise NotFittedError(
                "This SSVEP_TDCA instance is not fitted yet. "
                "Call 'fit' with appropriate arguments before using this method."
            )

        corr_array = self._tdca_corr_scores(X)
        rhos = np.tensordot(corr_array, self.fb_coefs, axes=([1], [0]))
        return [self.one_inv_[tau] for tau in np.argmax(rhos, axis=1)]

    def predict_proba(self, X):
        """Predict class probabilities.

        Parameters
        ----------
        X : :class:`mne.Epochs`
            Test data as MNE Epochs object.

        Returns
        -------
        y_pred : numpy.ndarray
            Probabilities per class, of shape ``(n_trials, n_classes)``.
        """
        check_is_fitted(
            self,
            [
                "classes_",
                "n_classes",
                "peaks_",
                "one_hot_",
                "one_inv_",
                "freqs_",
                "le_",
                "sfreq_",
            ],
        )
        if self.n_classes is None:
            raise NotFittedError(
                "This SSVEP_TDCA instance is not fitted yet. "
                "Call 'fit' with appropriate arguments before using this method."
            )

        corr_array = self._tdca_corr_scores(X)
        normalized_coefs = np.asarray(self.fb_coefs) / np.sum(self.fb_coefs)
        rhos = np.tensordot(corr_array, normalized_coefs, axes=([1], [0]))
        return _normalize_score_matrix(rhos)
