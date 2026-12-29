#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import inspect
import os
import os.path as op
import sys
import textwrap
from functools import cached_property

import matplotlib


matplotlib.use("agg")

from datetime import datetime

import sphinx_gallery  # noqa
from docutils import nodes
from numpydoc import docscrape, numpydoc  # noqa
from sphinx import addnodes
from sphinx_gallery.sorting import ExplicitOrder, FileNameSortKey  # noqa

import moabb  # noqa
from moabb.datasets.metadata import DATASET_METADATA_CATALOG


sys.path.insert(0, os.path.abspath("../"))
sys.path.insert(0, os.path.abspath("../../"))

# Check that the imported moabb matches the local source tree.
_local_init = op.join(op.dirname(__file__), "..", "..", "moabb", "__init__.py")
if op.isfile(_local_init):
    import re as _re

    with open(_local_init) as _f:
        _match = _re.search(r'^__version__\s*=\s*["\']([^"\']+)', _f.read(), _re.M)
    if _match and _match.group(1) != moabb.__version__:
        print(
            f"WARNING: Building docs with moabb v{moabb.__version__} but "
            f"source tree is v{_match.group(1)}. "
            f"Run 'pip install -e .' from the project root first."
        )

matplotlib.use("Agg")
# -- Project information -----------------------------------------------------

project = "moabb"
year = datetime.now().year
copyright = f"2018-{year} MOABB contributors"
author = "Alexandre Barachant, Vinay Jayaram, Sylvain Chevallier"

# "stable" for release builds (v* tags, deployed to /docs/), "dev" otherwise
# (develop, deployed to /dev/); set by the Docs workflow.
docs_version = (os.environ.get("MOABB_DOCS_VERSION") or "dev").strip().lower()
if docs_version not in ("dev", "stable"):
    raise ValueError(
        f"MOABB_DOCS_VERSION must be 'dev' or 'stable', got {docs_version!r}"
    )

# The short X.Y version
version = moabb.__version__
# The full version, including alpha/beta/rc tags
release = version if docs_version == "stable" else f"{moabb.__version__}-dev"

# Control the page title suffix in <title> tags for SEO
html_title = "MOABB Documentation"
html_short_title = "MOABB"


# -- General configuration ---------------------------------------------------

# If your documentation needs a minimal Sphinx version, state it here.
needs_sphinx = "2.0"

curdir = os.path.dirname(__file__)
sys.path.append(os.path.abspath(os.path.join(curdir, "sphinxext")))

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named "sphinx.ext.*") or your custom
# ones.
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.doctest",
    "sphinx.ext.todo",
    "sphinx.ext.coverage",
    "sphinx.ext.githubpages",
    "sphinx.ext.mathjax",
    "sphinx.ext.ifconfig",
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
    "sphinx.ext.linkcode",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinx_gallery.gen_gallery",
    "gh_substitutions",
    "dataset_timeline_ext",
    "macro_table_ext",
    "myst_parser",
    "numpydoc",
    "sphinx_favicon",
    "sphinxcontrib.jquery",
    "sphinx_sitemap",
    "sphinxext.opengraph",
]

_build_sitemap = os.environ.get("MOABB_BUILD_SITEMAP", "1").strip().lower()
if docs_version == "dev" or _build_sitemap in {"0", "false", "no"}:
    extensions = [ext for ext in extensions if ext != "sphinx_sitemap"]

# Dataset card extension settings.
# SVG auto-generation is on by default so stimulus protocol plots render in
# the published docs; disable via env var if needed for faster local builds.
dataset_card_generate_svgs = os.environ.get(
    "MOABB_DATASET_CARD_GENERATE_SVGS", "1"
).strip().lower() in {"1", "true", "yes"}


def linkcode_resolve(domain, info):  # noqa: C901
    """Determine the URL corresponding to a Python object.

    Parameters
    ----------
    domain : str
        Only useful when "py".
    info : dict
        With keys "module" and "fullname".

    Returns
    -------
    url : str
        The code URL.

    Notes
    -----
    This has been adapted to deal with our "verbose" decorator.
    Adapted from SciPy (doc/source/conf.py).
    """
    repo = "https://github.com/NeuroTechX/moabb"

    if domain != "py":
        return None
    if not info["module"]:
        return None

    modname = info["module"]
    fullname = info["fullname"]

    submod = sys.modules.get(modname)
    if submod is None:
        return None

    obj = submod
    for part in fullname.split("."):
        try:
            obj = getattr(obj, part)
        except Exception:
            return None

    if isinstance(obj, cached_property):
        obj = obj.func
    try:
        obj = inspect.unwrap(obj)
        fn = inspect.getsourcefile(obj)
    except Exception:
        fn = None
    if not fn:
        try:
            fn = inspect.getsourcefile(sys.modules[obj.__module__])
        except Exception:
            fn = None
    if not fn:
        return None
    fn = op.relpath(op.realpath(fn), start=op.dirname(op.realpath(moabb.__file__)))
    if fn.startswith(os.pardir + os.sep):
        return None
    fn = "/".join(op.normpath(fn).split(os.sep))  # in case on Windows

    try:
        source, lineno = inspect.getsourcelines(obj)
    except Exception:
        lineno = None

    if lineno:
        linespec = "#L%d-L%d" % (lineno, lineno + len(source) - 1)
    else:
        linespec = ""

    # if "dev" in moabb.__version__:
    #     kind = "develop"
    # else:
    #     kind = "master"
    return f"{repo}/blob/develop/moabb/{fn}{linespec}"


# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
curdir = os.path.dirname(__file__)
sys.path.append(os.path.abspath(os.path.join(curdir, "..", "moabb")))
sys.path.append(os.path.abspath(os.path.join(curdir, "sphinxext")))

sphinx_gallery_conf = {
    "examples_dirs": ["../../examples"],
    "gallery_dirs": ["auto_examples"],
    "doc_module": ("moabb", "mne"),
    "backreferences_dir": "generated",
    # Keep the FilterBank class page on case-insensitive file systems.
    "exclude_implicit_doc": {r"^moabb\.pipelines\.utils\.filterbank$"},
    "filename_pattern": "(/plot_|/tutorial_)",
    "default_thumb_file": "../images/moabb_logo_copy.png",
    "subsection_order": ExplicitOrder(
        [
            "../../examples/tutorials",
            "../../examples/paradigm_examples",
            "../../examples/data_management_and_configuration",
            "../../examples/how_to_benchmark",
            "../../examples/advanced_examples",
            "../../examples/learning_curve",
        ]
    ),
    "within_subsection_order": "FileNameSortKey",
    # Disable parallel when cache is cold to avoid Zenodo rate limiting
    "parallel": os.environ.get("SPHINX_GALLERY_PARALLEL", "true").lower() == "true",
}


autodoc_default_options = {}
autodoc_default_flags = {}
autosummary_generate = True

numpydoc_show_class_members = False

exclude_patterns = [
    "README.md",
    "build",
    "Thumbs.db",
    ".DS_Store",
    "**.ipynb_checkpoints",
]

# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]

# The suffix(es) of source filenames.
# You can specify multiple suffix as a list of string:
#
source_suffix = [".rst", ".md"]

# The master toctree document.
master_doc = "index"

# The language for content autogenerated by Sphinx. Refer to documentation
# for a list of supported languages.
#
# This is also used if you do content translation via gettext catalogs.
# Usually you set "language" from the command line for these cases.
language = "en"

# The name of the Pygments (syntax highlighting) style to use.
pygments_style = "sphinx"

# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.


html_theme = "pydata_sphinx_theme"
# ``version`` key of the entry in _static/versions.json that this build is.
switcher_version_match = docs_version
# Every build reads the switcher list from the dev deployment, so adding an
# entry only needs a develop push.
switcher_json_url = "https://moabb.neurotechx.com/dev/_static/versions.json"
# Theme options are theme-specific and customize the look and feel of a theme
# further.  For a list of options available for each theme, see the
# documentation.

html_theme_options = {
    "icon_links": [
        dict(
            name="GitHub",
            url="https://github.com/NeuroTechX/moabb",
            icon="fa-brands fa-github",
        ),
        dict(
            name="PyPI",
            url="https://pypi.org/project/moabb/",
            icon="fa-brands fa-python",
        ),
    ],
    "icon_links_label": "External Links",  # for screen reader
    "use_edit_page_button": True,
    "navigation_with_keys": False,
    "collapse_navigation": False,
    "navigation_depth": -1,
    "show_toc_level": 1,
    "nosidebar": True,
    "navbar_align": "left",
    "navbar_end": ["version-switcher", "theme-switcher", "navbar-icon-links"],
    "switcher": {
        "json_url": switcher_json_url,
        "version_match": switcher_version_match,
    },
    # Do not fetch json_url at build time: offline/PR builds and the first
    # dev deployment (before versions.json is online) would only warn.
    "check_switcher": False,
    "show_version_warning_banner": docs_version == "dev",
    "analytics": dict(google_analytics_id="G-5WJBKDMSTE"),
    "pygments_light_style": "friendly",
    "pygments_dark_style": "monokai",
    "logo": {
        "image_light": "moabb_light.svg",
        "image_dark": "moabb_dark.svg",
    },
    "secondary_sidebar_items": {
        "**": [
            "page-toc",
            "sg_download_links",
            "sg_launcher_links",
        ],
    },
    "footer_start": ["copyright"],
    "footer_end": ["sphinx-version", "theme-version"],
}

html_sidebars = {
    "whats_new": [],
    "paper_results": [],
    "dataset_summary": [],
    "api": [],
}

# The name of an image file (relative to this directory) to place at the top
# of the sidebar.
html_logo = "_static/moabb_logo.svg"

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ["_static"]

# Base URL for sitemap generation (required by sphinx_sitemap)
html_baseurl = "https://moabb.neurotechx.com/docs/"

# Sitemap configuration
sitemap_url_scheme = "{link}"
sitemap_excludes = [
    "genindex.html",
    "py-modindex.html",
    "search.html",
    "*sg_execution_times.html",
]

# -- OpenGraph / social sharing meta tags (sphinxext-opengraph) -----------
ogp_site_url = "https://moabb.neurotechx.com/docs/"
ogp_site_name = "MOABB - Mother of all BCI Benchmarks"
ogp_image = "https://moabb.neurotechx.com/docs/_static/moabb_og_card.png"
ogp_image_alt = "MOABB – reproducible EEG and BCI benchmarking in Python"
ogp_description_length = 200
ogp_type = "website"
ogp_custom_meta_tags = [
    '<meta name="twitter:card" content="summary_large_image" />',
    '<meta name="twitter:site" content="@NeuroTechX" />',
]

# Auto-generate unique social preview cards per page (uses matplotlib).
# Each page gets its own card with the page title, site name, and description.
# The static moabb_og_card.png is the fallback for pages without auto-generated cards.
ogp_social_cards = {
    "image": "_static/moabb_logo.png",
    "line_color": "#4a90d9",
}

# Extra files to copy to build output root (robots.txt, llms.txt, etc.)
html_extra_path = [
    "robots.txt",
    "llms.txt",
    "llms-full.txt",
    "google07a8f2e31a591297.html",
    "_redirects",
]

html_css_files = ["css/custom.css"]
html_js_files = ["js/section-nav-hierarchy.js"]


def _table_assets(app, pagename, templatename, context, doctree):
    """Load DataTables only where readers can use it."""
    if pagename not in ("dataset_summary", "paper_results"):
        return
    cdn = "https://cdn.datatables.net"
    app.add_css_file(f"{cdn}/2.3.5/css/dataTables.dataTables.css")
    app.add_css_file(f"{cdn}/buttons/3.2.6/css/buttons.dataTables.css")
    app.add_js_file(f"{cdn}/2.3.5/js/dataTables.js")
    app.add_js_file(f"{cdn}/buttons/3.2.6/js/dataTables.buttons.js")
    app.add_js_file(f"{cdn}/buttons/3.2.6/js/buttons.html5.js")
    if pagename == "paper_results":
        app.add_css_file(f"{cdn}/fixedcolumns/5.0.4/css/fixedColumns.dataTables.css")
        app.add_js_file(f"{cdn}/fixedcolumns/5.0.4/js/dataTables.fixedColumns.js")
    else:
        app.add_css_file(
            "https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&display=swap"
        )
        app.add_css_file("css/macro-table.css")
        app.add_js_file(f"{cdn}/buttons/3.2.6/js/buttons.colVis.js")
        app.add_js_file(f"{cdn}/buttons/3.2.6/js/buttons.print.js")
        app.add_js_file("js/sortable-numeric.js")
        app.add_js_file("js/macro-table.js")


def _prepare_html_page(app, doctree, docname):
    """Align visible headings and search descriptions with the page content."""
    if docname == "index" and app.builder.format == "html":
        # Keep the Sphinx navigation title, but let the homepage hero supply the H1.
        title = next(doctree.findall(nodes.title))
        title.parent.remove(title)
    meta = app.env.metadata[docname]
    for tag in doctree.findall(nodes.meta):
        if tag.get("name") == "description":
            meta["og:description"] = tag["content"]
            return
    if not docname.startswith("generated/"):
        return
    description = meta.get("og:description")
    if not description:
        content = next(doctree.findall(addnodes.desc_content), None)
        if content is None:
            return
        paragraph = next(
            (
                p
                for p in content.findall(nodes.paragraph)
                if not p.astext().startswith("Bases:")
            ),
            None,
        )
        if paragraph is None:
            return
        name = docname.rsplit(".", 1)[-1]
        description = textwrap.shorten(
            f"{name} in MOABB. {paragraph.astext()}", 165, placeholder="…"
        )
        meta["og:description"] = description
    doctree += nodes.meta(name="description", content=description)


def setup(app):
    app.connect("doctree-resolved", _prepare_html_page)
    app.connect("html-page-context", _table_assets)


# If true, links to the reST sources are added to the pages.
html_show_sourcelink = False
html_copy_source = False

# If true, "Created using Sphinx" is shown in the HTML footer. Default is True.
html_show_sphinx = False

# -- Options for HTMLHelp output ------------------------------------------

# Output file base name for HTML help builder.
htmlhelp_basename = "moabbdoc"

# accommodate different logo shapes (width values in rem)
xs = "2"
sm = "2.5"
md = "3"
lg = "4.5"
xl = "5"
xxl = "6"

html_context = {
    "build_dev_html": bool(int(os.environ.get("BUILD_DEV_HTML", False))),
    "default_mode": "light",
    "icon_links_label": "Quick Links",  # for screen reader
    "show_toc_level": 1,
    "github_user": "neurotechx",
    "github_repo": "moabb",
    "github_version": "develop",
    "doc_path": "docs/source",
    # Colab launcher for Sphinx-Gallery examples (see _templates/sg_launcher_links.html)
    "colab_repo": "NeuroTechX/moabb",
    "colab_branch": "gh-pages",
    # Docs are deployed under docs/ in gh-pages and moabb.github.io
    "colab_docs_path": "docs",
    "docs_version": docs_version,
    "dataset_count": len(DATASET_METADATA_CATALOG),
    # Homepage carousel highlighting MOABB components
    "carousel": [
        dict(
            title="Datasets",
            text="Access EEG datasets for motor imagery, P300, SSVEP, and c-VEP paradigms.",
            url="dataset_summary.html",
            img="homepage/datasets_overview.png",
        ),
        dict(
            title="Evaluations",
            text="Cross-session, cross-subject, and within-session evaluation schemes.",
            url="api.html#evaluations",
            img="homepage/crosssubj.png",
        ),
        dict(
            title="Preprocessing",
            text="Flexible preprocessing pipelines with MNE-Python integration.",
            url="auto_examples/advanced_examples/plot_pre_processing_steps.html",
            img="homepage/architecture.png",
        ),
        dict(
            title="Paradigms",
            text="Motor imagery, P300, SSVEP, and other BCI paradigms ready to use.",
            url="auto_examples/paradigm_examples/index.html",
            img="moabb_logo.png",
        ),
        dict(
            title="Analysis & Statistics",
            text="Comprehensive analysis tools, statistical tests, and visualizations.",
            url="auto_examples/advanced_examples/plot_statistical_analysis.html",
            img="homepage/statistical_analysis.png",
        ),
        dict(
            title="Benchmark Results",
            text="Explore the largest BCI EEG benchmark with standardized results.",
            url="paper_results.html",
            img="homepage/withinsess.png",
        ),
    ],
}


# -- Options for LaTeX output ---------------------------------------------

latex_elements = {
    # The paper size ("letterpaper" or "a4paper").
    #
    # "papersize": "letterpaper",
    # The font size ("10pt", "11pt" or "12pt").
    #
    # "pointsize": "10pt",
    # Additional stuff for the LaTeX preamble.
    #
    # "preamble": "",
    # Latex figure (float) alignment
    #
    # "figure_align": "htbp",
}

latex_logo = "_static/moabb_logo.svg"
latex_toplevel_sectioning = "part"

# Grouping the document tree into LaTeX files. List of tuples
# (source start file, target name, title,
#  author, documentclass [howto, manual, or own class]).
latex_documents = [
    (master_doc, "moabb.tex", "moabb Documentation", "Alexandre Barachant", "manual"),
]


# -- Fontawesome support -----------------------------------------------------

# here the "fab" and "fas" refer to "brand" and "solid" (determines which font
# file to look in). "fw" indicates fixed width.
brand_icons = ("apple", "linux", "windows", "discourse", "python")
fixed_icons = (
    # homepage:
    "book",
    "code-branch",
    "newspaper",
    "question-circle",
    "quote-left",
    # contrib guide:
    "bug",
    "comment",
    "hand-sparkles",
    "magic",
    "pencil-alt",
    "remove-format",
    "universal-access",
    "discourse",
    "python",
)
other_icons = (
    "hand-paper",
    "question",
    "rocket",
    "server",
    "code",
    "desktop",
    "terminal",
    "cloud-download-alt",
    "wrench",
    "hourglass",
)
icons = dict()
for icon in brand_icons + fixed_icons + other_icons:
    font = ("fab" if icon in brand_icons else "fas",)  # brand or solid font
    fw = ("fa-fw",) if icon in fixed_icons else ()  # fixed-width
    icons[icon] = font + fw

prolog = ""
for icon, classes in icons.items():
    prolog += f"""
.. |{icon}| raw:: html

    <i class="{" ".join(classes)} fa-{icon}"></i>
"""

prolog += """
.. |fix-bug| raw:: html

    <span class="fa-stack small-stack">
        <i class="fas fa-bug fa-stack-1x"></i>
        <i class="fas fa-ban fa-stack-2x"></i>
    </span>
"""

prolog += """
.. |ensp| unicode:: U+2002 .. EN SPACE
"""


# -- Options for manual page output ---------------------------------------

# One entry per manual page. List of tuples
# (source start file, name, description, authors, manual section).
man_pages = [(master_doc, "moabb", "moabb Documentation", [author], 1)]


# -- Options for Texinfo output -------------------------------------------

# Grouping the document tree into Texinfo files. List of tuples
# (source start file, target name, title, author,
#  dir menu entry, description, category)
texinfo_documents = [
    (
        master_doc,
        "moabb",
        "moabb Documentation",
        author,
        "moabb",
        "Mother of all BCI benchmarks.",
        "Miscellaneous",
    ),
]

# Example configuration for intersphinx: refer to the Python standard library.
intersphinx_mapping = {
    "python": ("https://docs.python.org/{.major}".format(sys.version_info), None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
    "sklearn": ("https://scikit-learn.org/stable/", None),
    "mne": ("https://mne.tools/stable/", None),
    "skorch": ("https://skorch.readthedocs.io/en/stable/", None),
    "torch": ("https://docs.pytorch.org/docs/stable/", None),
    "pandas": ("https://pandas.pydata.org/pandas-docs/stable/", None),
}

# -- Nitpick: sklearn-inherited docstrings -----------------------------------
# sklearn generates docstrings at runtime for set_params(), get_params(),
# set_*_request() (metadata routing) etc.  These use numpydoc conventions
# (array-like, shape, default=…) that Sphinx nitpicky mode cannot resolve.
# We cannot fix these at source because the docstrings live in sklearn, not
# in this project.
nitpick_ignore_regex = [
    # sklearn numpydoc conventions used in auto-generated method docstrings
    (r"py:class", r"default.*"),
    (r"py:class", r"optional"),
    (r"py:class", r"shape"),
    (r"py:class", r"array-like"),
    (r"py:class", r"n_\w+"),
    (r"py:class", r"True"),
    (r"py:class", r"False"),
    (r"py:class", r"numeric"),
    (r"py:class", r"RandomState instance"),
    (r"py:class", r"\d+\.?"),
    (r"py:class", r"string"),
    (r"py:class", r"strings"),
    (r"py:class", r"boolean"),
    (r"py:class", r"Unused"),
    (r"py:class", r"ignored"),
    (r"py:class", r"callable"),
    (r"py:class", r"length.*"),
]

# -- Options for sphinx-gallery ----------------------------------------------
favicons = [
    {"rel": "icon", "href": "moabb_notext.svg", "type": "image/svg+xml"},
    {"rel": "apple-touch-icon", "href": "moabb_logo.png"},
]

# -- Options for MyST --------------------------------------------------------
# Required due to README.md file starting at H2 not H1
suppress_warnings = ["myst.header"]
