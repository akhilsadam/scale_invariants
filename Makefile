.ONESHELL:
SHELL=/bin/bash

# allowed input arguments
# ngpu \in Z^+

# folder structure
auto=src/auto
init=${auto}/init
install=${auto}/install

# make commands
system_run: # env configuration on login nodes first for automation (and since cluster is air-gapped)
	source ${init}/conda_up.sh
	source ${init}/venv_up.sh
	uv pip install -r ${install}/requirements.txt
	python3 ${auto}/deploy_system.py
	- deactivate
	- conda deactivate

run: # env reinstall serves as audit (since cluster is air-gapped)
	source ${init}/conda_up.sh
	source ${init}/venv_up.sh
	uv pip install -r ${install}/requirements.txt
	python3 src/train.py
	- deactivate
	- conda deactivate

_ins:
	source ${init}/conda_up.sh
	source ${init}/venv_up.sh
	uv pip install -r ${install}/requirements.txt
	- deactivate
	- conda deactivate