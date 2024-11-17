#!/bin/bash
#
#$ -cwd
#$ -V
#$ -j y
#$ -w e
#$ -S /bin/bash
#$ -l h_core=0
#$ -l gpu=1
#$ -N scale_invariants_jupyter
#$ -q ibgpu.q
#$ -o /dev/null

date
jupyter lab --NotebookApp.token='' --port ${JPORT} --no-browser
date