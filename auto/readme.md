# automation 

initialization [`init`]
- `sg_up` starts job (if on cluster)
- `conda_up` activates conda (if on cluster)
- `venv_up` activates virtualenv
- runs python

repository management [`repo`]
- automates git tagging
- creates Singularity def file & images

installation requirements [`install`]
- `requirements.txt`

Complete feature installs require one set of the following:
- `>=Python3.10, git, singularity`
- recent `conda`

Alternatively, generated images can be used with just `singularity`.