# Not read by the build: no subdir() reaches this file
# (tools/maint_tools/check_install_overlap.py check lists it as inactive).
# The root install_subdir('scikitplot') installs this folder's files.
# Kept for reference; a subdir() for it must not install those files again.
#
# scikitplot/_externals/_jupyter_ext/_jupyter_ai_assistant/meson.build
#
# Install all public headers under site-packages
# Use install_data()   → individual files
# Use install_subdir() → whole directory (better)

# install_data(
#   ['_static/ai-assistant.css', '_static/ai-assistant.js', '_static/ai-tools.svg', ...],
#   install_dir: get_option('datadir') / 'scikitplot/_externals/_jupyter_ext/_jupyter_ai_assistant'
# )
# install_subdir(
#   '_static',
#   install_dir: py.get_install_dir() / 'scikitplot/_externals/_jupyter_ext/_jupyter_ai_assistant'
# )
