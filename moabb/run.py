import logging
from argparse import ArgumentParser

import mne

from moabb.benchmark import benchmark
from moabb.utils import set_download_dir, set_log_level


log = logging.getLogger(__name__)


def parser_init():
    parser = ArgumentParser(prog="moabb", description="Main run script for MOABB")

    parser.add_argument(
        "-mne_p",
        "--mne_data",
        dest="mne_data",
        type=str,
        default=None,
        help="Folder where to save and load the datasets with mne structure.",
    )

    parser.add_argument(
        "-p",
        "--pipelines",
        dest="pipelines",
        type=str,
        default="./pipelines/",
        help="Folder containing the pipelines to evaluates.",
    )
    parser.add_argument(
        "-e",
        "--evaluations",
        dest="evaluations",
        type=str,
        nargs="+",
        default=None,
        help="Evaluation types to be run, space separated. "
        'Options - "WithinSession", "CrossSession", "CrossSubject". '
        "By default, all 3 types of evaluations will be done",
    )
    parser.add_argument(
        "-r",
        "--results",
        dest="results",
        type=str,
        default="./results/",
        help="Folder to store the results.",
    )
    parser.add_argument(
        "-f",
        "--force-update",
        dest="force",
        action="store_true",
        default=False,
        help="Force evaluation of cached pipelines.",
    )

    parser.add_argument(
        "-v", "--verbose", dest="verbose", action="store_true", default=False
    )
    parser.add_argument(
        "-d",
        "--debug",
        dest="debug",
        action="store_true",
        default=False,
        help="Print debug level parse statements. Overrides verbose",
    )
    parser.add_argument(
        "-o",
        "--output",
        dest="output",
        type=str,
        default="./",
        help="Analysis output folder. Multiple evaluations each get a subdirectory.",
    )
    parser.add_argument(
        "--threads", dest="threads", type=int, default=1, help="Number of threads to run"
    )
    parser.add_argument(
        "--plot",
        dest="plot",
        action="store_true",
        default=False,
        help="Plot results after computing. Defaults false",
    )
    parser.add_argument(
        "-c",
        "--contexts",
        dest="context",
        type=str,
        default=None,
        help="File path to context.yml file that describes context parameters."
        "If none, assumes all defaults. Must contain an entry for all "
        "paradigms described in the pipelines",
    )
    return parser


def main(argv=None):
    """Run a MOABB benchmark from the command line.

    Entry point of the ``moabb`` console script, also used by
    ``python -m moabb.run``.

    Parameters
    ----------
    argv : list of str | None
        Command-line arguments without the program name. If None, they are
        read from ``sys.argv``.

    Returns
    -------
    int
        Exit status (0 on success).
    """
    # set logs
    mne.set_log_level(False)

    parser = parser_init()
    options = parser.parse_args(argv)
    if options.debug:
        set_log_level("DEBUG")
    elif options.verbose:
        set_log_level("INFO")

    if options.mne_data is not None:
        set_download_dir(options.mne_data)

    # call within session benchmark
    benchmark(
        pipelines=options.pipelines,
        evaluations=options.evaluations,
        results=options.results,
        overwrite=options.force,
        output=options.output,
        n_jobs=options.threads,
        plot=options.plot,
        contexts=options.context,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
