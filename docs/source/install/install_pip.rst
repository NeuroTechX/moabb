.. _install_pip:

Installing from PyPI
~~~~~~~~~~~~~~~~~~~~

MOABB can be installed via pip from `PyPI <https://pypi.org/project/moabb>`__.

.. warning::
    MOABB requires **Python 3.11 or newer**.

.. note::
    We recommend the most updated version of pip to install from PyPI.

Below are the installation commands for the most common use cases.

.. code-block:: bash

   python -m pip install moabb

Choose the extras you need. For example, to enable deep learning,
carbon emissions tracking and interactive plots, run

.. code-block:: bash

   python -m pip install "moabb[deeplearning,carbonemission,interactive]"

For the full set of extras, including documentation and tests, use
``python -m pip install "moabb[all]"``.

For Riemannian deep learning pipelines on covariance (SPD) matrices, such as
SPDNet, TSMNet or Tensor-CSPNet, see `SPD Learn <https://spdlearn.org/>`__,
which works with MOABB datasets.

For help, search the `GitHub issues <https://github.com/NeuroTechX/moabb/issues>`__.
