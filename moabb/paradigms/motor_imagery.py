"""Motor Imagery Paradigms."""

import abc
import logging

from moabb.datasets import utils
from moabb.datasets.fake import FakeDataset
from moabb.paradigms.base import BaseParadigm


log = logging.getLogger(__name__)


class BaseMotorImagery(BaseParadigm):
    """Base Motor imagery paradigm.

    Please use one of the child classes
    """

    def __init__(
        self,
        filters=([7, 35],),
        events=None,
        tmin=0.0,
        tmax=None,
        baseline=None,
        channels=None,
        resample=None,
        scorer=None,
        overlap=None,
        reject_by_annotation=True,
    ):
        if overlap is not None and not (0 <= overlap < 100):
            raise ValueError("overlap must be in [0, 100)")

        super().__init__(
            filters=filters,
            events=events,
            channels=channels,
            baseline=baseline,
            resample=resample,
            tmin=tmin,
            tmax=tmax,
            overlap=overlap,
            scorer=scorer,
            reject_by_annotation=reject_by_annotation,
        )

    def is_valid(self, dataset):
        ret = True
        if not (dataset.paradigm == "imagery"):
            ret = False

        # check if dataset has required events
        if self.events:
            if not set(self.events) <= set(dataset.event_id.keys()):
                ret = False

        # we should verify list of channels, somehow
        return ret

    @abc.abstractmethod
    def used_events(self, dataset):
        pass

    @property
    def datasets(self):
        if self.tmax is None:
            interval = None
        else:
            interval = self.tmax - self.tmin
        return utils.dataset_search(
            paradigm="imagery", events=self.events, interval=interval, has_all_events=True
        )

    @property
    def scoring(self):
        if self.scorer is not None:
            return self.scorer
        return "accuracy"


class LeftRightImagery(BaseMotorImagery):
    """Motor Imagery for left hand/right hand classification.

    Metric is 'roc_auc' by default

    Parameters
    ----------

    fmin: float (default 8)
        cutoff frequency (Hz) for the high pass filter.

    fmax: float (default 32)
        cutoff frequency (Hz) for the low pass filter.

    Notes
    -----
    **Why 8-32 Hz by default.** The default band-pass filter (``fmin=8``,
    ``fmax=32``) keeps the mu (about 8-13 Hz) and beta (about 13-30 Hz)
    rhythms, whose event-related desynchronization and synchronization carry
    most of the motor-imagery information. It also removes slow drifts and
    most ocular activity, and limits the high-frequency muscle activity that
    a classifier could otherwise exploit instead of brain activity [3]_. MOABB
    applies the same preprocessing to every dataset so that pipelines are
    compared on equal terms: the MOABB benchmark [1]_ filters all
    motor-imagery datasets to 8-32 Hz, following the BCI literature [2]_.
    The filter is an IIR filter with MNE's default parameters (4th-order
    Butterworth, applied forward and backward).

    The default serves comparability; it is not a requirement. If your
    pipeline needs another band (deep-learning models often use a wider one),
    change it and report the band you used:

    - ``LeftRightImagery(fmin=4, fmax=40)`` filters to another band.
    - ``LeftRightImagery(fmin=None, fmax=None)`` disables the filter.
    - ``fmin=None`` alone gives a low-pass filter at ``fmax``, and
      ``fmax=None`` alone a high-pass filter at ``fmin``.
    - :class:`FilterBankLeftRightImagery` applies a bank of bands, set
      with its ``filters`` argument.

    To get the signal with no paradigm preprocessing at all, load it from the
    dataset object (``dataset.get_data()``) instead of from the paradigm.

    References
    ----------
    .. [1] S. Chevallier, I. Carrara, B. Aristimunha, P. Guetschel, S. Sedlar,
           B. Lopes, S. Velut, S. Khazem and T. Moreau. The largest EEG-based
           BCI reproducibility study for open science: the MOABB benchmark.
           arXiv:2404.15319 (2024). https://arxiv.org/abs/2404.15319
    .. [2] C. S. Nam, A. Nijholt and F. Lotte (eds.). Brain-Computer
           Interfaces Handbook: Technological and Theoretical Advances.
           CRC Press (2018).
    .. [3] V. Jayaram and A. Barachant. MOABB: trustworthy algorithm
           benchmarking for BCIs. Journal of Neural Engineering 15(6), 066011
           (2018). https://doi.org/10.1088/1741-2552/aadea0
    """

    def __init__(
        self,
        fmin=8,
        fmax=32,
        events=None,
        tmin=0.0,
        tmax=None,
        baseline=None,
        channels=None,
        resample=None,
        scorer=None,
        overlap=None,
        reject_by_annotation=True,
    ):
        if events is not None:
            raise ValueError("LeftRightImagery dont accept events")
        super().__init__(
            filters=[[fmin, fmax]],
            events=["left_hand", "right_hand"],
            tmin=tmin,
            tmax=tmax,
            baseline=baseline,
            channels=channels,
            resample=resample,
            overlap=overlap,
            scorer=scorer,
            reject_by_annotation=reject_by_annotation,
        )

    def used_events(self, dataset):
        return {ev: dataset.event_id[ev] for ev in self.events}

    @property
    def scoring(self):
        if self.scorer is not None:
            return self.scorer
        return "roc_auc"


class FilterBankLeftRightImagery(LeftRightImagery):
    """Filter Bank Motor Imagery for left hand/right hand classification.

    Metric is 'roc_auc' by default

    Parameters
    ----------

    filters: list of list (defaults ([8, 12], [12, 16], [16, 20], [20, 24], [24, 28], [28, 32]))
        bank of bandpass filter to apply.

    """

    def __init__(
        self,
        filters=([8, 12], [12, 16], [16, 20], [20, 24], [24, 28], [28, 32]),
        events=None,
        tmin=0.0,
        tmax=None,
        baseline=None,
        channels=None,
        resample=None,
        scorer=None,
        overlap=None,
        reject_by_annotation=True,
    ):
        if events is not None:
            raise ValueError("LeftRightImagery dont accept events")
        BaseMotorImagery.__init__(
            self,
            filters=filters,
            events=["left_hand", "right_hand"],
            tmin=tmin,
            tmax=tmax,
            baseline=baseline,
            channels=channels,
            resample=resample,
            overlap=overlap,
            scorer=scorer,
            reject_by_annotation=reject_by_annotation,
        )

    def used_events(self, dataset):
        return {ev: dataset.event_id[ev] for ev in self.events}

    @property
    def scoring(self):
        if self.scorer is not None:
            return self.scorer
        return "roc_auc"


class MotorImagery(BaseMotorImagery):
    """N-class motor imagery.

    By default, metric is 'roc-auc' if 2 classes and 'accuracy' if more

    Parameters
    ----------

    events: List of str
        event labels used to filter datasets (e.g. if only motor imagery is
        desired).

    n_classes: int,
        number of classes each dataset must have. If events is given,
        requires all imagery sorts to be within the events list.

    fmin: float (default 8)
        cutoff frequency (Hz) for the high pass filter.

    fmax: float (default 32)
        cutoff frequency (Hz) for the low pass filter.

    Notes
    -----
    **Why 8-32 Hz by default.** The default band-pass filter (``fmin=8``,
    ``fmax=32``) keeps the mu (about 8-13 Hz) and beta (about 13-30 Hz)
    rhythms, whose event-related desynchronization and synchronization carry
    most of the motor-imagery information. It also removes slow drifts and
    most ocular activity, and limits the high-frequency muscle activity that
    a classifier could otherwise exploit instead of brain activity [3]_. MOABB
    applies the same preprocessing to every dataset so that pipelines are
    compared on equal terms: the MOABB benchmark [1]_ filters all
    motor-imagery datasets to 8-32 Hz, following the BCI literature [2]_.
    The filter is an IIR filter with MNE's default parameters (4th-order
    Butterworth, applied forward and backward).

    The default serves comparability; it is not a requirement. If your
    pipeline needs another band (deep-learning models often use a wider one),
    change it and report the band you used:

    - ``MotorImagery(fmin=4, fmax=40)`` filters to another band.
    - ``MotorImagery(fmin=None, fmax=None)`` disables the filter.
    - ``fmin=None`` alone gives a low-pass filter at ``fmax``, and
      ``fmax=None`` alone a high-pass filter at ``fmin``.
    - :class:`FilterBankMotorImagery` applies a bank of bands, set with
      its ``filters`` argument.

    To get the signal with no paradigm preprocessing at all, load it from the
    dataset object (``dataset.get_data()``) instead of from the paradigm.

    References
    ----------
    .. [1] S. Chevallier, I. Carrara, B. Aristimunha, P. Guetschel, S. Sedlar,
           B. Lopes, S. Velut, S. Khazem and T. Moreau. The largest EEG-based
           BCI reproducibility study for open science: the MOABB benchmark.
           arXiv:2404.15319 (2024). https://arxiv.org/abs/2404.15319
    .. [2] C. S. Nam, A. Nijholt and F. Lotte (eds.). Brain-Computer
           Interfaces Handbook: Technological and Theoretical Advances.
           CRC Press (2018).
    .. [3] V. Jayaram and A. Barachant. MOABB: trustworthy algorithm
           benchmarking for BCIs. Journal of Neural Engineering 15(6), 066011
           (2018). https://doi.org/10.1088/1741-2552/aadea0
    """

    def __init__(
        self,
        n_classes=None,
        fmin=8,
        fmax=32,
        events=None,
        tmin=0.0,
        tmax=None,
        baseline=None,
        channels=None,
        resample=None,
        scorer=None,
        overlap=None,
        reject_by_annotation=True,
    ):
        super().__init__(
            filters=[[fmin, fmax]],
            events=events,
            tmin=tmin,
            tmax=tmax,
            baseline=baseline,
            channels=channels,
            resample=resample,
            overlap=overlap,
            scorer=scorer,
            reject_by_annotation=reject_by_annotation,
        )
        self.n_classes = n_classes
        # used_events refreshes n_classes from each dataset when it is None;
        # only a value the user passed limits the events taken from datasets.
        self._n_classes_given = n_classes is not None

        if self.events is None:
            log.warning("Choosing from all possible events")
        elif self.n_classes is not None:
            if n_classes > len(self.events):  # was assert, now raises properly
                raise ValueError(
                    f"n_classes ({n_classes}) exceeds number of events ({len(self.events)})"
                )

    def is_valid(self, dataset):
        ret = True
        if not dataset.paradigm == "imagery":
            ret = False
        elif not self._n_classes_given and self.events is None:
            pass
        elif self.events is None:
            if not len(dataset.event_id) >= self.n_classes:
                ret = False
        else:
            overlap = len(set(self.events) & set(dataset.event_id.keys()))
            if self._n_classes_given and not overlap >= self.n_classes:
                ret = False
            elif not self._n_classes_given and overlap == 0:
                ret = False
        return ret

    def used_events(self, dataset):
        out = {}
        if self.events is None:
            for k, v in dataset.event_id.items():
                out[k] = v
                if self._n_classes_given and len(out) == self.n_classes:
                    break
        else:
            for event in self.events:
                if event in dataset.event_id.keys():
                    out[event] = dataset.event_id[event]
                if self._n_classes_given and len(out) == self.n_classes:
                    break
        if not self._n_classes_given:
            self.n_classes = len(out)
        if len(out) < self.n_classes:
            raise (
                ValueError(
                    f"Dataset {dataset.code} did not have enough "
                    f"events in {self.events} to run analysis"
                )
            )
        return out

    @property
    def datasets(self):
        if self.tmax is None:
            interval = None
        else:
            interval = self.tmax - self.tmin
        return utils.dataset_search(
            paradigm="imagery",
            events=self.events,
            interval=interval,
            has_all_events=False,
        )

    @property
    def scoring(self):
        if self.scorer is not None:
            return self.scorer
        if self.n_classes == 2:
            return "roc_auc"
        return "accuracy"


class Imagery(MotorImagery):
    """N-class imagery paradigm (motor imagery and imagined speech).

    Thin alias for :class:`MotorImagery` that signals the umbrella
    ``paradigm="imagery"`` tag covers both motor imagery and imagined
    speech datasets. Defaults match :class:`MotorImagery` (8-32 Hz
    bandpass), so existing motor-imagery scripts can swap names without
    behavior changes. For imagined-speech-tuned defaults, use
    :class:`SpeechImagery` instead.
    """


class SpeechImagery(MotorImagery):
    """Imagined speech paradigm with broadband defaults.

    Imagined speech (silently rehearsing words, phonemes, or phrases)
    shares the ``paradigm="imagery"`` tag with motor imagery and is
    decoded with the same pipeline machinery, but the relevant spectral
    content extends well beyond the motor mu/beta band. Defaults follow
    Aguilera-Rodriguez et al. (2025), *Sci Data* 12:1543, who report a
    1-100 Hz bandpass with a 60 Hz notch on a 4-class Spanish vowel set.

    Parameters
    ----------
    fmin: float (default 1)
        cutoff frequency (Hz) for the high pass filter.
    fmax: float (default 100)
        cutoff frequency (Hz) for the low pass filter.

    See Also
    --------
    MotorImagery : Base motor imagery paradigm for the remaining parameters.
    """

    def __init__(
        self,
        n_classes=None,
        fmin=1,
        fmax=100,
        events=None,
        tmin=0.0,
        tmax=None,
        baseline=None,
        channels=None,
        resample=None,
        scorer=None,
        overlap=None,
        reject_by_annotation=True,
    ):
        super().__init__(
            n_classes=n_classes,
            fmin=fmin,
            fmax=fmax,
            events=events,
            tmin=tmin,
            tmax=tmax,
            baseline=baseline,
            channels=channels,
            resample=resample,
            scorer=scorer,
            overlap=overlap,
            reject_by_annotation=reject_by_annotation,
        )


class FilterBankMotorImagery(MotorImagery):
    """Filter bank n-class motor imagery.

    By default, metric is 'roc-auc' if 2 classes and 'accuracy' if more

    Parameters
    ----------

    events: List of str
        event labels used to filter datasets (e.g. if only motor imagery is
        desired).

    n_classes: int,
        number of classes each dataset must have. If events is given,
        requires all imagery sorts to be within the events list.
    """

    def __init__(
        self,
        n_classes=2,
        filters=([8, 12], [12, 16], [16, 20], [20, 24], [24, 28], [28, 32]),
        events=None,
        tmin=0.0,
        tmax=None,
        baseline=None,
        channels=None,
        resample=None,
        scorer=None,
        overlap=None,
        reject_by_annotation=True,
    ):
        BaseMotorImagery.__init__(
            self,
            filters=filters,
            events=events,
            tmin=tmin,
            tmax=tmax,
            baseline=baseline,
            channels=channels,
            resample=resample,
            overlap=overlap,
            scorer=scorer,
            reject_by_annotation=reject_by_annotation,
        )
        self.n_classes = n_classes

        if self.events is None:
            log.warning("Choosing from all possible events")
        else:
            if n_classes > len(self.events):  # was assert, now raises properly
                raise ValueError(
                    f"n_classes ({n_classes}) exceeds number of events ({len(self.events)})"
                )

    def is_valid(self, dataset):
        ret = True
        if not dataset.paradigm == "imagery":
            ret = False
        if self.events is None:
            if not len(dataset.event_id) >= self.n_classes:
                ret = False
        else:
            overlap = len(set(self.events) & set(dataset.event_id.keys()))
            if not overlap >= self.n_classes:
                ret = False
        return ret

    def used_events(self, dataset):
        out = {}
        if self.events is None:
            for k, v in dataset.event_id.items():
                out[k] = v
                if len(out) == self.n_classes:
                    break
        else:
            for event in self.events:
                if event in dataset.event_id.keys():
                    out[event] = dataset.event_id[event]
                if len(out) == self.n_classes:
                    break
        if len(out) < self.n_classes:
            raise (
                ValueError(
                    f"Dataset {dataset.code} did not have enough "
                    f"events in {self.events} to run analysis"
                )
            )
        return out

    @property
    def datasets(self):
        if self.tmax is None:
            interval = None
        else:
            interval = self.tmax - self.tmin
        return utils.dataset_search(
            paradigm="imagery",
            events=self.events,
            interval=interval,
            has_all_events=False,
        )

    @property
    def scoring(self):
        if self.scorer is not None:
            return self.scorer
        if self.n_classes == 2:
            return "roc_auc"
        return "accuracy"


class FakeImageryParadigm(LeftRightImagery):
    """Fake Imagery for left hand/right hand classification."""

    @property
    def datasets(self):
        return [FakeDataset(["left_hand", "right_hand"], paradigm="imagery")]

    def is_valid(self, dataset):
        return dataset.paradigm == "imagery"
