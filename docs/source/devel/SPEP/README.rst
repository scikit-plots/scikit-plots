:orphan:

######################################################################
Scikit-plots Enhancement Proposals
######################################################################

Scikit-plots Enhancement Proposals (SPEP), inspired by
Matplotlib `MEP's <https://matplotlib.org/devdocs/devel/MEP/index.html>`__
and cpython's `PEP's <https://www.python.org/dev/peps/>`__ but less formal,
are design documents for large or controversial changes to scikit-plots.
These documents should provide a discussion of both why and how the changes
should be made.

To create a new SPEP open a pull request (PR) adding a file based on
:ref:`the template <spep-template>` to this the SPEP directory. For the
initial PR only a rough description is required and it should be
merged quickly. Further detailed discussion can happen in follow on
PRs.

Each proposal states its status in a ``:Status:`` field and is listed once in
``index.rst``, under the caption of that status. When the status changes,
change both in the same pull request;
``python tools/maint_tools/check_spep_index.py`` checks them.

.. seealso::

   * PEP's  : https://www.python.org/dev/peps/
   * MEP's  : https://matplotlib.org/devdocs/devel/MEP/index.html
   * SLEP's : https://scikit-learn-enhancement-proposals.readthedocs.io/en/latest/index.html
