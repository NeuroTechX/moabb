"""Canonical recording-device names, for grouping trials by device.

``METADATA.acquisition.hardware`` is free text: one amplifier is written many
ways ("g.USBamp (g.tec)", "g.tec g.USBamp", "g.USBAmp (g.tec, Austria)").
:func:`canonical_device` maps it to one name per amplifier family, the value
of the ``device`` column of the paradigm metadata. A dataset naming only the
manufacturer gets ``"<manufacturer> (model not given)"``, so it is not
silently grouped with a specific model; an unmatched string is kept as is.
"""

import re


# shortcut: device families are recognized from free text; add a tested alias
# when a new amplifier family appears in the acquisition metadata.
_DEVICES = (
    (r"usb ?amp", "g.tec g.USBamp"),
    (r"nautilus", "g.tec g.Nautilus"),
    (r"hiamp", "g.tec g.HIamp"),
    (r"mobilab", "g.tec g.MOBIlab"),
    (r"unicorn", "g.tec Unicorn"),
    (r"brain ?amp", "Brain Products BrainAmp"),
    (r"actichamp", "Brain Products actiCHamp"),
    (r"liveamp", "Brain Products LiveAmp"),
    (r"\bactive ?two\b", "BioSemi ActiveTwo"),
    (r"synamps", "Neuroscan SynAmps"),
    (r"net amps|\bges ?(?:300|400)\b", "EGI Geodesic Net Amps"),
    (r"\bepoc\b", "Emotiv EPOC"),
    (r"eego", "ANT Neuro eego"),
    (r"neusen", "Neuracle NeuSen"),
    (r"brk-nsw 2\.0\b", "Neuracle BRK-NSW 2.0"),
    (r"\bsmarting\b", "mBrainTrain Smarting"),
    (r"nexus", "MindMedia NeXus"),
    (r"cyton", "OpenBCI Cyton"),
    (r"zhentec nt1\b", "ZhenTec NT1"),
    (r"dsi-", "Wearable Sensing DSI"),
)

# These catalog descriptions identify a manufacturer without naming an amplifier.
_MANUFACTURERS = (
    (r"g\.?tec(?: amplifier| gmbh| medical engineering gmbh)?", "g.tec"),
    (
        r"brain ?products(?: acticap| mr-compatible \d+-channel eeg)?"
        r"|brainvision \(brain products gmbh\)|acticap, brain products gmbh",
        "Brain Products",
    ),
    (
        r"ant neuro(?: \(\d+-channel\))?|\d+ ag/agcl electrode cap \(ant neuro\)",
        "ANT Neuro",
    ),
    (
        r"neuracle(?: \d+-channel (?:wireless )?eeg(?: \(\d+ eeg channels retained\))?)?",
        "Neuracle",
    ),
    (r"zhentec(?: eeg system)?", "ZhenTec"),
    (r"biosemi", "BioSemi"),
    (r"(?:magstim )?egi", "EGI"),
    (r"emotiv", "Emotiv"),
    (r"mbraintrain", "mBrainTrain"),
    (r"openbci", "OpenBCI"),
    (
        r"(?:wuhan greentech 32-channel ag/agcl cap, )?brickcom(?: wireless amplifier)?",
        "Brickcom",
    ),
)


def canonical_device(hardware):
    """Canonical device name of a free-text ``hardware`` description.

    Parameters
    ----------
    hardware : str | None
        ``METADATA.acquisition.hardware`` of a dataset.

    Returns
    -------
    str
        The amplifier family (e.g. ``"g.tec g.USBamp"``), the text itself when
        no family matches, or ``"unknown"`` when ``hardware`` is empty.
    """
    if not hardware or not str(hardware).strip():
        return "unknown"
    original = str(hardware).strip()
    text = original.casefold()
    devices = [name for pattern, name in _DEVICES if re.search(pattern, text)]
    if len(devices) == 1:
        return devices[0]
    if devices:
        return original
    for pattern, manufacturer in _MANUFACTURERS:
        if re.fullmatch(pattern, text):
            return f"{manufacturer} (model not given)"
    return original
