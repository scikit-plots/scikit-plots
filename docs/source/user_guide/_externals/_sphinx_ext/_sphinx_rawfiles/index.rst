.. currentmodule:: scikitplot._externals._sphinx_ext._sphinx_rawfiles

.. _externals-sphinx-ext-sphinx-rawfiles-index:

======================================================================
Raw files
======================================================================

``_sphinx_rawfiles`` copies files from the documentation source into the
finished site as they are, for example a ``robots.txt``.

**A new site does not need it.**  Sphinx does the same by itself with
`html_extra_path
<https://www.sphinx-doc.org/en/master/usage/configuration.html#confval-html_extra_path>`__.
This extension stays for the sites that use it already.

What to use instead
----------------------------------------------------------------------

Put the files into a folder of their own and name that folder in ``conf.py``::

   html_extra_path = ["extra"]

Its content lands at the root of the site, in every build::

   extra/robots.txt        ->  robots.txt
   extra/demo/index.html   ->  demo/index.html

Enable it
----------------------------------------------------------------------

Name the module inside the package::

   extensions += [
       "scikitplot._externals._sphinx_ext._sphinx_rawfiles._rawfiles",
   ]

   rawfiles = ["robots.txt"]

The package alone has no ``setup`` function: Sphinx warns and copies nothing.
Paths are relative to the source folder and keep their place in the site.

Limits
----------------------------------------------------------------------

* A folder can be copied once.  The next build into the same output folder
  stops with ``FileExistsError``.
* A file in a subfolder needs that folder in the site already.  Where it is
  missing, the build stops with ``FileNotFoundError``.
* A name that does not exist stops the build in the same way.
