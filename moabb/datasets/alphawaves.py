#!/usr/bin/env python
# -*- coding: UTF-8 -*-

import os

import mne
import numpy as np
from scipy.io import loadmat

from moabb.datasets import download as dl
from moabb.datasets.base import BaseDataset
from moabb.datasets.metadata.schema import (
    AcquisitionMetadata,
    BCIApplicationMetadata,
    DatasetMetadata,
    DataStructureMetadata,
    DocumentationMetadata,
    ExperimentMetadata,
    ParadigmSpecificMetadata,
    ParticipantMetadata,
    PreprocessingMetadata,
    SignalProcessingMetadata,
    Tags,
)


ALPHAWAVES_URL = "https://zenodo.org/record/2348892/files/"


class Rodrigues2017(BaseDataset):
    """Alphawaves dataset

    Dataset containing EEG recordings of subjects in a simple
    resting-state eyes open/closed experimental protocol. Data were recorded
    during a pilot experiment taking place in the GIPSA-lab, Grenoble,
    France, in 2017 [1]_.

    **Dataset Description**

    This experiment was conducted to
    provide a simple yet reliable set of EEG signals carrying very distinct
    signatures on each experimental condition. It can be useful for researchers
    and students looking for an EEG dataset to perform tests with signal
    processing and machine learning algorithms.

    I. Participants

    A total of 20 volunteers participated in the experiment (7 females), with
    mean (sd) age 25.8 (5.27) and median 25.5. 18 subjects were between 19 and
    28 years old. Two participants with age 33 and 44 were outside this range.
    MOABB exposes 19 of the 20 recorded subjects (subject 7 is skipped by
    the loader); the Zenodo record and the report describe all 20.

    II. Procedures

    EEG signals were acquired using a standard research grade amplifier
    (g.USBamp, g.tec, Schiedlberg, Austria) and the EC20 cap equipped with 16
    wet electrodes (EasyCap, Herrsching am Ammersee, Germany), placed according
    to the 10-10 international system. The reference was placed on the
    right earlobe and the ground at the AFz scalp location.
    We acquired the data with no digital filter and a sampling frequency of 512Hz
    was used.

    Each participant underwent one session consisting of
    ten blocks of ten seconds of EEG data recording.
    Five blocks were recorded while a subject was keeping his eyes
    closed (condition 1) and the others while his eyes were open (condition 2).
    The two conditions were alternated. Before the onset of each block, the
    subject was asked to close or open his eyes according to the experimental
    condition.

    We supply an online and open-source example working with Python [2]_.

    References
    ----------

    .. [1] G. Cattan, P. L. Coelho Rodrigues, and M. Congedo,
           ‘EEG Alpha Waves Dataset’, 2018.
           Available: https://hal.archives-ouvertes.fr/hal-02086581

    .. [2] Rodrigues PLC. Alpha-Waves-Dataset [Internet].
           Grenoble: GIPSA-lab; 2018. Available from:
           https://github.com/plcrodrigues/Alpha-Waves-Dataset

    Notes
    -----

    .. versionadded:: 1.1.0

    """

    METADATA = DatasetMetadata(
        acquisition=AcquisitionMetadata(
            sampling_rate=512.0,
            channel_types={"eeg": 16},
            montage="standard_1005",
            hardware="g.tec g.USBamp",
            sensor_type="wet electrodes",
            reference="right earlobe",
            ground="AFz",
            cap_manufacturer="EasyCap",
            cap_model="EC20",
            software="OpenViBE",
            filters="no digital filter",
            sensors=[
                "Cz",
                "FC5",
                "FC6",
                "Fp1",
                "Fp2",
                "Fz",
                "O1",
                "O2",
                "Oz",
                "P3",
                "P4",
                "P7",
                "P8",
                "Pz",
                "T7",
                "T8",
            ],
            line_freq=50.0,
        ),
        participants=ParticipantMetadata(
            n_subjects=19,
            health_status="healthy",
            gender={"female": 7, "male": 12},
            age_mean=25.8,
            age_std=5.27,
            age_median=25.5,
            age_min=19,
            age_max=44,
            ages=[
                27,
                23,
                44,
                26,
                26,
                26,
                19,
                19,
                26,
                25,
                22,
                22,
                33,
                24,
                25,
                26,
                28,
                24,
                26,
            ],
            sexes=[
                "male",
                "male",
                "male",
                "male",
                "male",
                "male",
                "male",
                "male",
                "female",
                "female",
                "male",
                "male",
                "male",
                "male",
                "female",
                "female",
                "female",
                "female",
                "female",
            ],
        ),
        experiment=ExperimentMetadata(
            events={"closed": 1, "open": 2},
            paradigm="rstate",
            n_classes=2,
            class_labels=["closed", "open"],
            trial_duration=10,
            study_design="Subjects alternated between keeping eyes closed (condition 1) and eyes open (condition 2) while EEG was recorded",
        ),
        documentation=DocumentationMetadata(
            doi="10.5281/zenodo.2348891",
            associated_paper_doi="hal-02086581",
            publication_year=2018,
            investigators=[
                "Grégoire Cattan",
                "Pedro Luiz Coelho Rodrigues",
                "Marco Congedo",
            ],
            senior_author="Marco Congedo",
            institution="GIPSA-lab, CNRS, University Grenoble-Alpes, Grenoble INP",
            institution_department="GIPSA-lab",
            institution_address="11 rue des Mathématiques, Grenoble Campus BP46, F-38402, France",
            country="FR",
            contact_info=["pedro-luiz.coelho-rodrigues@grenoble-inp.fr"],
            ethics_approval=["All participants provided written informed consent"],
            repository="Zenodo",
            data_url="https://doi.org/10.5281/zenodo.2348891",
            license="CC-BY-4.0",
            keywords=[
                "Electroencephalography (EEG)",
                "occipital dominant rhythm",
                "alpha waves",
                "experimentation",
            ],
            how_to_acknowledge=(
                "Please cite: Cattan, Rodrigues & Congedo (2018). "
                "EEG Alpha Waves Dataset. GIPSA-lab Research Report. "
                "https://hal.science/hal-02086581"
            ),
        ),
        tags=Tags(
            pathology=["Healthy"], modality=["Resting State"], type=["Resting-state"]
        ),
        preprocessing=PreprocessingMetadata(
            data_state="raw",
            preprocessing_applied=False,
            artifact_methods=None,
            re_reference=None,
        ),
        signal_processing=SignalProcessingMetadata(
            feature_extraction=["ERS"], frequency_bands={"alpha": [8, 12]}
        ),
        bci_application=BCIApplicationMetadata(applications=None),
        paradigm_specific=ParadigmSpecificMetadata(detected_paradigm="rstate"),
        data_structure=DataStructureMetadata(
            n_trials=10,
            n_trials_per_class={"closed": 5, "open": 5},
            n_blocks=10,
            block_duration_s=10.0,
            trials_context="one session of ten 10 s blocks per subject (5 eyes closed, 5 eyes open)",
        ),
        file_format="mat",
        data_processed=False,
    )
    nemar_id = "nm000221"
    nemar_use_bids = True

    def __init__(self, subjects=None, sessions=None):
        subject_list = list(range(1, 6 + 1)) + list(range(8, 20 + 1))
        super().__init__(
            subjects=subject_list,
            sessions_per_subject=1,
            events={"closed": 1, "open": 2},
            code="Rodrigues2017",
            interval=[0, 10],
            paradigm="rstate",
            doi="10.5281/zenodo.2348891",
            selected_subjects=subjects,
            selected_sessions=sessions,
        )

    def _get_single_subject_data(self, subject):
        """return data for a single subject"""

        dirpath = self.data_path(subject)[0]
        filepath = os.listdir(dirpath)[0]

        data = loadmat(os.path.join(dirpath, filepath))

        S = data["SIGNAL"][:, 1:17]
        stim_close = data["SIGNAL"][:, 17]
        stim_open = data["SIGNAL"][:, 18]
        stim = 1 * stim_close + 2 * stim_open
        chnames = [
            "Fp1",
            "Fp2",
            "FC5",
            "Fz",
            "FC6",
            "T7",
            "Cz",
            "T8",
            "P7",
            "P3",
            "Pz",
            "P4",
            "P8",
            "O1",
            "Oz",
            "O2",
            "stim",
        ]
        chtypes = ["eeg"] * 16 + ["stim"]
        X = np.concatenate([S * 1e-6, stim[:, None]], axis=1).T

        info = mne.create_info(
            ch_names=chnames, sfreq=512, ch_types=chtypes, verbose=False
        )
        raw = mne.io.RawArray(data=X, info=info, verbose=False)
        raw.set_montage("colin27_1020")

        return {"0": {"0": raw}}

    def data_path(
        self, subject, path=None, force_update=False, update_path=None, verbose=None
    ):
        if subject not in self.subject_list:
            raise (ValueError("Invalid subject number"))

        url = "{:s}subject_{:02d}.mat".format(ALPHAWAVES_URL, subject)
        file_path = dl.data_path(
            url, "ALPHAWAVES", path=path, force_update=force_update, verbose=verbose
        )

        return [file_path]
