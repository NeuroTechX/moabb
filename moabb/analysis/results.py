import hashlib
import importlib.util
import os
import os.path as osp
import re
import types
import warnings
from datetime import datetime
from itertools import chain

import numpy as np
import pandas as pd
from mne import get_config, set_config
from sklearn.base import BaseEstimator
from sklearn.pipeline import Pipeline
from sklearn.utils.metadata_routing import get_routing_for_object

from moabb.utils import _open_lock_hdf5


_carbonfootprint = importlib.util.find_spec("codecarbon") is not None


def __getattr__(name):
    if name == "h5py":
        import h5py

        globals()["h5py"] = h5py
        return h5py
    if name == "_get_path":
        from mne.datasets.utils import _get_path

        globals()["_get_path"] = _get_path
        return _get_path
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_ADDRESS_RE = re.compile(r"0x[\w]+>")


def _postprocess_pipeline_params(params):
    """Extract deep params for any postprocess_pipeline nested inside ForkPipelines.

    ``ForkPipelines`` stores branch estimators in a ``transformers`` list whose
    ``FixedPipeline`` repr omits step parameters. Collecting deep params only
    when a ``"postprocess_pipeline"`` step is present preserves bit-for-bit
    digest compatibility for default pipelines while isolating caches across
    different postprocessing configurations.
    """
    if not isinstance(params, dict):
        return None
    extra = {}
    for key, value in params.items():
        if not (
            isinstance(key, str)
            and (key == "transformers" or key.endswith("__transformers"))
            and isinstance(value, list)
        ):
            continue
        for item in value:
            if not (isinstance(item, tuple) and len(item) == 2):
                continue
            branch_name, branch = item
            steps = getattr(branch, "steps", None)
            if not isinstance(steps, list):
                continue
            for step_name, step in steps:
                if step_name == "postprocess_pipeline":
                    extra[f"{key}__{branch_name}__{step_name}"] = (
                        step.get_params()
                        if issubclass(type(step), BaseEstimator)
                        else step
                    )
    return extra or None


def get_string_rep(obj):
    if issubclass(type(obj), BaseEstimator):
        params = obj.get_params()
    else:
        params = obj
    extra = _postprocess_pipeline_params(params)
    if extra is not None:
        params = {**params, **extra}
    str_repr = repr(params)
    if "<lambda> at " in str_repr:
        warnings.warn(
            "You are probably using a classifier with a lambda function"
            " as an attribute. Lambda functions can only be identified"
            " by memory address which MOABB does not consider. To avoid"
            " issues you can use named functions defined using the def"
            " keyword instead.",
            RuntimeWarning,
            stacklevel=2,
        )
    str_no_addresses = _ADDRESS_RE.sub(
        "0x__", str_repr
    )  # \w also includes _ for address such as 0x__
    return str_no_addresses.replace("\n", "").encode("utf8")


def get_digest(obj):
    """Return hash of an object repr.

    If there are memory addresses, wipes them
    """
    return hashlib.md5(get_string_rep(obj)).hexdigest()


class _RenderedStep:
    def __init__(self, step):
        self.text = repr(step)

    def __repr__(self):
        return self.text


def _plain_classifier_pipeline(clf, process):
    """Keep user-defined parameter representations on their original path."""
    if type(clf) is not Pipeline or "get_params" in vars(clf):
        return False
    if process is not None:
        from moabb.datasets.preprocessing import FixedPipeline

        if type(process) is not FixedPipeline:
            return False

    scalars = (type(None), bool, int, float, str, bytes, types.FunctionType)
    options = clf.get_params(deep=False)
    steps = options["steps"]
    # scikit-learn 1.10 defaults Pipeline.transform_input to ("X_val",).
    if type(steps) is not list or any(
        type(v) not in scalars
        and not (type(v) is tuple and all(type(s) is str for s in v))
        for k, v in options.items()
        if k != "steps"
    ):
        return False
    for entry in steps:
        if type(entry) is not tuple or len(entry) != 2:
            return False
        name, estimator = entry
        cls = type(estimator)
        if (
            type(name) is not str
            or not cls.__module__.startswith(("sklearn.", "moabb."))
            or cls.__repr__ is not BaseEstimator.__repr__
            or cls.get_params is not BaseEstimator.get_params
            or "get_params" in vars(estimator)
            or any(
                type(v) not in scalars for v in estimator.get_params(deep=False).values()
            )
        ):
            return False
    return True


def get_pipeline_digest(process_pipeline, clf_pipeline):
    full_pipeline = Pipeline(steps=[("process", process_pipeline), ("clf", clf_pipeline)])
    params = full_pipeline.get_params()
    if _plain_classifier_pipeline(clf_pipeline, process_pipeline):
        # sklearn renders this classifier in both "steps" and "clf".
        params["clf"] = _RenderedStep(clf_pipeline)
        params["steps"] = [("process", process_pipeline), ("clf", params["clf"])]
    return get_digest(params)


class _EvaluationPipelines(dict):
    """Snapshot the input digests for one dataset's planning, writes and export."""

    def __init__(self, pipelines, process_pipeline, dataset_code):
        super().__init__(pipelines)
        self.dataset_code = dataset_code
        self.process_pipeline = process_pipeline
        self.digests = _pipeline_digests(pipelines, process_pipeline, pipelines)


def _pipeline_digests(pipelines, process_pipeline, names):
    if (
        isinstance(pipelines, _EvaluationPipelines)
        and process_pipeline is pipelines.process_pipeline
    ):
        return {name: pipelines.digests[name] for name in names}
    return {
        name: get_pipeline_digest(process_pipeline, pipelines[name]) for name in names
    }


_MAX_BUFFERED_SCORE_ROWS = 8192


def _serialize_classes(value):
    if value is None or (isinstance(value, (float, np.floating)) and np.isnan(value)):
        return ""
    return str(value)


def _score_frames(blocks):
    """Assemble HDF5 score groups with matching columns into one DataFrame."""
    if len(blocks) < 2:
        return [pd.DataFrame(block) for block in blocks]

    def layout(block):
        size = len(block["subject"])
        if not size:
            return None
        signature = []
        for name, value in block.items():
            if isinstance(value, np.ndarray):
                if value.shape != (size,) or value.dtype.kind not in "biuf":
                    return None
            elif isinstance(value, list):
                if len(value) != size:
                    return None
            elif not isinstance(value, (str, bytes, int, float, np.integer, np.floating)):
                return None
            signature.append((name, type(value), getattr(value, "dtype", None)))
        return tuple(signature)

    # Keep pandas' per-group validation and type inference for other file layouts.
    layouts = map(layout, blocks)
    first_layout = next(layouts)
    if first_layout is None or any(other != first_layout for other in layouts):
        return [pd.DataFrame(block) for block in blocks]

    sizes = [len(block["subject"]) for block in blocks]
    columns = {}
    for name, first in blocks[0].items():
        parts = [block[name] for block in blocks]
        if isinstance(first, np.ndarray):
            columns[name] = np.concatenate(parts)
        elif isinstance(first, list):
            columns[name] = list(chain.from_iterable(parts))
        else:
            dtype = object if isinstance(first, (str, bytes)) else None
            columns[name] = np.repeat(np.asarray(parts, dtype=dtype), sizes)
    return [pd.DataFrame(columns)]


class Results:
    """Class to hold results from the evaluation.evaluate method.

    Appropriate test would be to ensure the result of 'evaluate' is
    consistent and can be accepted by 'results.add'

    Saves dataframe per pipeline and can query to see if particular
    subject has already been run
    """

    def __init__(
        self,
        evaluation_class,
        paradigm_class,
        suffix="",
        overwrite=False,
        hdf5_path=None,
        additional_columns=None,
    ):
        """Class that will abstract result storage."""
        from moabb.evaluations.base import BaseEvaluation
        from moabb.paradigms.base import BaseParadigm

        if not issubclass(
            evaluation_class, BaseEvaluation
        ):  # was assert, raises properly
            raise TypeError(
                f"evaluation_class must be a subclass of BaseEvaluation, "
                f"got {evaluation_class}"
            )
        if not issubclass(paradigm_class, BaseParadigm):  # was assert
            raise TypeError(
                f"paradigm_class must be a subclass of BaseParadigm, got {paradigm_class}"
            )

        if additional_columns is None:
            self.additional_columns = []
        else:
            if not all(isinstance(ac, str) for ac in additional_columns):  # was assert
                raise TypeError("all additional_columns must be strings")
            self.additional_columns = additional_columns

        if hdf5_path is None:
            from mne.datasets.utils import _get_path

            if get_config("MOABB_RESULTS") is None:
                # Use MNE_DATA if configured (env var or config file),
                # otherwise fall back to ~/mne_data
                mne_data = get_config("MNE_DATA")
                if mne_data is None:
                    mne_data = osp.join(osp.expanduser("~"), "mne_data")
                set_config("MOABB_RESULTS", mne_data)
            self.mod_dir = _get_path(None, "MOABB_RESULTS", "results")
            # was previously stored in the moabb source file folder:
            # self.mod_dir = osp.dirname(osp.abspath(inspect.getsourcefile(moabb)))
        else:
            self.mod_dir = osp.abspath(hdf5_path)
        self.filepath = osp.join(
            self.mod_dir,
            "results",
            paradigm_class.__name__,
            evaluation_class.__name__,
            "results{}.hdf5".format("_" + suffix),
        )

        os.makedirs(osp.dirname(self.filepath), exist_ok=True)

        if overwrite or not osp.isfile(self.filepath):
            # Another writer may populate the file before we obtain the lock.
            with _open_lock_hdf5(self.filepath, "w" if overwrite else "a") as f:
                if "create_time" not in f.attrs:
                    f.attrs["create_time"] = np.bytes_(
                        datetime.now().strftime("%Y-%m-%d, %H:%M")
                    )

    _score_key = ""
    _score_grids = {}

    def _score_digests(self, pipelines, process_pipeline, names):
        keys = _pipeline_digests(pipelines, process_pipeline, names)
        if not self._score_key:
            return keys
        # get_params omits metadata requests, and grids can differ by name.
        return {
            name: self._score_key
            + get_digest(
                (
                    name,
                    get_routing_for_object(pipelines[name]),
                    self._score_grids.get(name),
                )
            )
            + key
            for name, key in keys.items()
        }

    def add(self, results, pipelines, process_pipeline):  # noqa: C901
        """Add results."""

        def to_list(res):
            if isinstance(res, dict):
                return [res]
            elif not isinstance(res, list):
                raise ValueError(
                    "Results are given as neither dict norlist but {}".format(
                        type(res).__name__
                    )
                )
            else:
                return res

        if not results:
            return

        col_names = ["score", "time", "samples", "samples_test", "n_classes"]
        if _carbonfootprint:
            n_cols = 6
            col_names.append("carbon_emission")
        else:
            n_cols = 5

        digests = self._score_digests(pipelines, process_pipeline, results)
        add_cols_tuple = tuple(self.additional_columns)
        n_add_cols = len(add_cols_tuple)

        with _open_lock_hdf5(self.filepath, "r+") as f:
            for name, data_dict in results.items():
                digest = digests[name]
                if digest not in f:
                    ppline_grp = f.create_group(digest)
                    ppline_grp.attrs["name"] = name
                    ppline_grp.attrs["repr"] = repr(pipelines[name])
                else:
                    ppline_grp = f[digest]

                dlist = to_list(data_dict)
                d1 = dlist[0]  # FIXME: handle multiple session ?
                dname = d1["dataset"].code
                if dname not in ppline_grp:
                    import h5py

                    dset = ppline_grp.create_group(dname)
                    dset.attrs["n_subj"] = len(d1["dataset"].subject_list)
                    dset.attrs["n_sessions"] = d1["dataset"].n_sessions
                    dt = h5py.special_dtype(vlen=str)

                    if _carbonfootprint:
                        dset.create_dataset(
                            "codecarbon_task_name", (0,), dtype=dt, maxshape=(None,)
                        )

                    dset.create_dataset("id", (0, 2), dtype=dt, maxshape=(None, 2))
                    dset.create_dataset(
                        "data",
                        (0, n_cols + n_add_cols),
                        dtype="f4",
                        maxshape=(None, n_cols + n_add_cols),
                    )
                    dset.create_dataset("classes", (0,), dtype=dt, maxshape=(None,))
                    dset.attrs["channels"] = d1["n_channels"]
                    dset.attrs.create(
                        "columns", col_names + self.additional_columns, dtype=dt
                    )
                else:
                    dset = ppline_grp[dname]

                id_ds = dset["id"]
                data_ds = dset["data"]
                n_existing = data_ds.shape[1]
                n_new = len(dlist)
                old_len = len(id_ds)
                new_len = old_len + n_new
                id_ds.resize(new_len, 0)
                data_ds.resize(new_len, 0)
                has_cc_task = _carbonfootprint and "codecarbon_task_name" in dset
                if has_cc_task:
                    cc_ds = dset["codecarbon_task_name"]
                    cc_ds.resize(new_len, 0)
                has_classes = "classes" in dset
                if not has_classes and any(
                    _serialize_classes(d.get("classes")) for d in dlist
                ):
                    import h5py

                    dt = h5py.special_dtype(vlen=str)
                    dset.create_dataset("classes", (old_len,), dtype=dt, maxshape=(None,))
                    has_classes = True
                if has_classes:
                    classes_ds = dset["classes"]
                    classes_ds.resize(new_len, 0)

                ids_batch = np.empty((n_new, 2), dtype=object)
                total_cols = n_cols + n_add_cols
                data_batch = np.empty((n_new, total_cols), dtype="f4")
                cc_names_batch = np.empty(n_new, dtype=object) if has_cc_task else None
                classes_batch = np.empty(n_new, dtype=object) if has_classes else None

                for i, d in enumerate(dlist):
                    ids_batch[i, 0] = str(d["subject"])
                    ids_batch[i, 1] = str(d["session"])
                    data_batch[i, 0] = d["score"]
                    data_batch[i, 1] = d["time"]
                    data_batch[i, 2] = d["n_samples"]
                    data_batch[i, 3] = d.get("n_samples_test", np.nan)
                    data_batch[i, 4] = d.get("n_classes", np.nan)
                    if has_classes:
                        classes_batch[i] = _serialize_classes(d.get("classes"))
                    col_offset = 5
                    if _carbonfootprint:
                        ce = d.get("carbon_emission", np.nan)
                        data_batch[i, 5] = ce[0] if isinstance(ce, tuple) else ce
                        col_offset = 6
                        if has_cc_task:
                            cc_names_batch[i] = str(d.get("codecarbon_task_name", ""))
                    if n_add_cols:
                        try:
                            for j, ac in enumerate(add_cols_tuple):
                                data_batch[i, col_offset + j] = d[ac]
                        except KeyError:
                            raise ValueError(
                                f"Additional columns: {self.additional_columns} "
                                f"were specified in the evaluation, but results"
                                f" contain only these keys: {d.keys()}."
                            ) from None

                id_ds[old_len:new_len, :] = ids_batch
                # An existing file may lack new columns or order them differently,
                # so match columns by name, not by position.
                columns = col_names + self.additional_columns
                rows = np.full((n_new, n_existing), np.nan, dtype="f4")
                for j, col in enumerate(dset.attrs["columns"]):
                    col = col.decode() if isinstance(col, bytes) else str(col)
                    if col in columns:
                        rows[:, j] = data_batch[:, columns.index(col)]
                data_ds[old_len:new_len, :] = rows
                if has_cc_task:
                    cc_ds[old_len:new_len] = cc_names_batch
                if has_classes:
                    classes_ds[old_len:new_len] = classes_batch

    @staticmethod
    def _to_dataframe_from_file(f, digests=None, dataset_code=None, cached_ids=None):
        blocks, frames = [], []
        pending_rows = 0
        if digests is not None:
            digest_items = ((d, f[d]) for d in dict.fromkeys(digests) if d in f)
        else:
            digest_items = f.items()

        for _digest, p_group in digest_items:
            name = p_group.attrs["name"]
            if dataset_code is not None:
                if dataset_code not in p_group:
                    continue
                dset_items = [(dataset_code, p_group[dataset_code])]
            else:
                dset_items = p_group.items()

            for dname, dset in dset_items:
                array = dset["data"][:]
                ids = cached_ids[_digest] if cached_ids is not None else dset["id"][:]
                cols = [
                    c.decode() if isinstance(c, bytes) else str(c)
                    for c in dset.attrs["columns"]
                ]
                data_dict = {col: array[:, idx] for idx, col in enumerate(cols)}
                id0 = ids[:, 0]
                id1 = ids[:, 1]
                data_dict["subject"] = [
                    s.decode() if isinstance(s, bytes) else str(s) for s in id0
                ]
                data_dict["session"] = [
                    s.decode() if isinstance(s, bytes) else str(s) for s in id1
                ]
                data_dict["channels"] = dset.attrs["channels"]
                data_dict["n_sessions"] = dset.attrs["n_sessions"]
                data_dict["dataset"] = dname
                data_dict["pipeline"] = name
                if _carbonfootprint and "codecarbon_task_name" in dset:
                    data_dict["codecarbon_task_name"] = [
                        s.decode() if isinstance(s, bytes) else str(s)
                        for s in dset["codecarbon_task_name"][:]
                    ]
                if "classes" in dset:
                    data_dict["classes"] = [
                        s if s else np.nan
                        for s in (
                            v.decode() if isinstance(v, bytes) else str(v)
                            for v in dset["classes"][:]
                        )
                    ]
                if frames:
                    frames.append(pd.DataFrame(data_dict))
                    continue
                blocks.append(data_dict)
                pending_rows += max(1, len(ids))
                # Keep memory bounded, including files with many empty groups.
                if pending_rows > _MAX_BUFFERED_SCORE_ROWS:
                    frames.extend(map(pd.DataFrame, blocks))
                    blocks.clear()

        if blocks:
            frames = _score_frames(blocks)
            blocks.clear()
        if not frames:
            return pd.DataFrame()
        result = frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True)
        for col in ("samples_test", "n_classes", "classes"):
            if col not in result.columns:
                result[col] = np.nan
        return result

    def to_dataframe(self, pipelines=None, process_pipeline=None):
        # get the list of pipeline hash
        digests = None
        if pipelines is not None and process_pipeline is not None:
            digests = self._score_digests(pipelines, process_pipeline, pipelines).values()
        elif pipelines is not None or process_pipeline is not None:
            raise ValueError(
                "Either both of none of pipelines and process_pipeline must be specified."
            )

        with _open_lock_hdf5(self.filepath, "r") as f:
            dataset_code = (
                pipelines.dataset_code
                if isinstance(pipelines, _EvaluationPipelines)
                else None
            )
            return self._to_dataframe_from_file(
                f, digests=digests, dataset_code=dataset_code
            )

    def batch_not_yet_computed_or_cached_df(
        self, pipelines, dataset, subjects, process_pipeline
    ):
        """Atomically compute work_plan and, if complete, return cached dataframe.

        Returns
        -------
        work_plan : dict
            Same format as :func:`batch_not_yet_computed`.
        cached_df : pd.DataFrame | None
            Dataframe for selected pipelines when ``work_plan`` is empty.
            ``None`` when there is still work to do.
        """
        return self._read_work_plan(
            pipelines, dataset, subjects, process_pipeline, load_scores=True
        )

    def _read_work_plan(
        self, pipelines, dataset, subjects, process_pipeline, *, load_scores
    ):
        digests = self._score_digests(pipelines, process_pipeline, pipelines)
        dcode = dataset.code
        with _open_lock_hdf5(self.filepath, "r") as f:
            cached_ids = {} if load_scores else None
            score_groups = []
            computed_subjects = {}
            for digest in dict.fromkeys(digests.values()):
                dset = f.get(f"{digest}/{dcode}")
                if dset is None:
                    computed_subjects[digest] = set()
                    continue
                ids = dset["id"]
                if load_scores:
                    ids = ids[:]
                    cached_ids[digest] = ids
                else:
                    score_groups.append((dset, ids.shape))
                computed_subjects[digest] = {
                    s.decode() if isinstance(s, bytes) else str(s) for s in ids[:, 0]
                }

            work_plan = {}
            for subject in subjects:
                subj_str = str(subject)
                missing = {
                    name: pipelines[name]
                    for name, digest in digests.items()
                    if subj_str not in computed_subjects[digest]
                }
                if missing:
                    work_plan[subject] = missing

            if work_plan:
                return work_plan, None
            # For suspect shapes, let the normal reader report the original error.
            if not load_scores and all(
                _score_rows_match(group, shape) for group, shape in score_groups
            ):
                return work_plan, None

            cached_df = self._to_dataframe_from_file(
                f, digests=digests.values(), dataset_code=dcode, cached_ids=cached_ids
            )
            return work_plan, cached_df

    def batch_not_yet_computed(self, pipelines, dataset, subjects, process_pipeline):
        """Check all subjects at once with a single HDF5 read.

        Parameters
        ----------
        pipelines : dict of pipeline instance.
            A dict containing the sklearn pipeline to evaluate.
        dataset : Dataset instance
            The dataset to check for.
        subjects : list
            List of subjects to check.
        process_pipeline : Pipeline | None
            The processing pipeline.

        Returns
        -------
        dict
            A dict mapping subject -> {pipeline_name: pipeline} for subjects
            that still need computation. Subjects with all pipelines computed
            are omitted.
        """
        lookup = self.batch_not_yet_computed_or_cached_df
        # Extensions may customize export validation or delegate to another store.
        if (
            type(self) is not Results
            or self._to_dataframe_from_file is not _CACHE_FRAME_READER
            or getattr(lookup, "__func__", None) is not _BATCH_CACHE_LOOKUP
            or getattr(lookup, "__self__", None) is not self
        ):
            work_plan, _ = lookup(pipelines, dataset, subjects, process_pipeline)
        else:
            work_plan, _ = self._read_work_plan(
                pipelines, dataset, subjects, process_pipeline, load_scores=False
            )
        return work_plan

    def not_yet_computed(self, pipelines, dataset, subj, process_pipeline):
        """Check if a results is missing.

        Parameters
        ----------
        pipelines : dict of pipeline instance.
            A dict containing the sklearn pipeline to evaluate.
        dataset : Dataset instance
            The dataset to check for
        subj : str
            The subject to check for
        process_pipeline : Pipeline | None
            Optional pipeline to apply to the data after the preprocessing.
            This pipeline must be "fixed" because it will not be trained,
            i.e. no call to ``fit`` will be made.

        Returns
        -------
        dict
            A dict containing the pipelines to compute.
        """
        return self.batch_not_yet_computed(
            pipelines, dataset, [subj], process_pipeline
        ).get(subj, {})


def _score_rows_match(group, id_shape):
    data_shape = getattr(group.get("data"), "shape", None) or ()
    classes = group.get("classes")
    return (
        len(id_shape) == len(data_shape) == 2
        and id_shape[1] >= 2
        and data_shape[0] == id_shape[0]
        and (classes is None or getattr(classes, "shape", None) == (id_shape[0],))
    )


# Keep the original methods so class-level replacements also use the extension path.
_BATCH_CACHE_LOOKUP = Results.batch_not_yet_computed_or_cached_df
_CACHE_FRAME_READER = Results._to_dataframe_from_file
_RESULT_HOOKS = (_BATCH_CACHE_LOOKUP, Results.add, Results.to_dataframe)
