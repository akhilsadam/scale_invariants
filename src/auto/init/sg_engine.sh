#!/bin/bash
#
#$ -cwd
#$ -V
#$ -j y
#$ -S /bin/bash
#$ -l h_core=0
#$ -q ibgpu.q

date
make -B run
date