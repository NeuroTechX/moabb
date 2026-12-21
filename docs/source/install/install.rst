.. meta::
   :description: Install MOABB with pip on Python 3.11 or newer, verify your installation, or set up a development environment from source.

.. _installation:

Installation
============

Use **Python 3.11 or newer**. In a terminal with your Python environment
activated, install the stable release from `PyPI <https://pypi.org/project/moabb/>`__.

.. code-block:: bash

   python -m pip install moabb

Check that Python can import MOABB and print its version.

.. code-block:: bash

   python -c "import moabb; print(moabb.__version__)"

Next, run the :ref:`Quickstart <quickstart-example>` or follow
:doc:`the first tutorial <../auto_examples/tutorials/tutorial_0_plot_getting_started>`.

Other installation options
--------------------------

- :ref:`install_pip` covers optional dependencies for deep learning, emissions tracking and visualization.
- :ref:`install_source` explains how to test development versions and contribute changes.

.. toctree::
   :hidden:

   install_pip
   install_source
