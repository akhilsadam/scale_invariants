#!/bin/bash
#
#$ -cwd
#$ -V
#$ -j y
#$ -w e
#$ -S /bin/bash
#$ -l h_core=0
#$ -P scale_invariants
#$ -q ibgpu.q

date
make -B run
date