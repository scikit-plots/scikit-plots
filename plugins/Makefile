# python ./tools/maint_tools/generate_usage_skills.py check
check:
	python ../tools/maint_tools/generate_usage_skills.py check

# python ./tools/maint_tools/generate_usage_skills.py sync
sync:
	python ../tools/maint_tools/generate_usage_skills.py sync

# One module (or skill) only, for example where other modules' optional
# dependencies are absent:  make sync-module MODULE=scikitplot.seaborn
# The full `check` stays the gate.
check-module:
	python ../tools/maint_tools/generate_usage_skills.py check --module "$(MODULE)"

sync-module:
	python ../tools/maint_tools/generate_usage_skills.py sync --module "$(MODULE)"
