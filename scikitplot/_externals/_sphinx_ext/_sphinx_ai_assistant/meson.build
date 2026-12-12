# scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/meson.build
#
# Install all public headers under site-packages
# Use install_data()   → individual files
# Use install_subdir() → whole directory (better)

# install_data(
#   ['_static/ai-assistant.css', '_static/ai-assistant.js', '_static/ai-tools.svg', ...],
#   install_dir: get_option('datadir') / 'scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant'
# )
#
# Legacy, kept for reference. The root meson.build installs the whole tree
# with install_subdir('scikitplot', install_dir: py.get_install_dir()), _static/
# included, so this rule installed each of its 49 files a second time to the
# same place: meson-python wrote them twice to the wheel and printed
# "Duplicate name: '.../_sphinx_ai_assistant/_static/...'" (Windows wheel run,
# 2026-12). tools/maint_tools/check_install_overlap.py check now fails on such
# a rule. Restore it only if the root rule stops installing this folder (for
# example, by adding it to that rule's exclude_directories).
# install_subdir(
#   '_static',
#   install_dir: py.get_install_dir() / 'scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant'
# )
