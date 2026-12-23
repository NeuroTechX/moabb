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

.. grid:: 1 1 2 2

    .. grid-item-card::
        :text-align: center

        .. card-header::

            .. rst-class:: font-weight-bold mb-0

                Install via ``pip``

            .. rst-class:: card-subtitle mt-0

                For Beginners

        .. image:: ../../source/_static/moabb_install.png
           :alt: MOABB Installer with pip

        Install the stable release and choose optional dependencies for
        deep learning, emissions tracking or interactive plots.

        .. card-footer::

            .. button-ref:: install_pip
                :ref-type: ref
                :color: primary
                :shadow:
                :class: font-weight-bold

                Installing from PyPI


    .. grid-item-card::
        :text-align: center

        .. card-header::

            .. rst-class:: font-weight-bold mb-0

               Install from source

            .. rst-class:: card-subtitle mt-0

                For Advanced Users

        .. image:: https://mne.tools/stable/_images/mne_installer_console.png
           :alt: Terminal Window

        Set up a development environment to test new features or
        contribute changes on GitHub.

        .. card-footer::

            .. button-ref:: install_source
                :ref-type: ref
                :color: primary
                :shadow:
                :class: font-weight-bold

                Set up a development environment

.. toctree::
   :hidden:

   install_pip
   install_source
