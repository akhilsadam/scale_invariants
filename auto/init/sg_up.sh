#!/bin/bash --login
source ~/.bashrc

HOSTNAME=$(hostname)

if [[ $HOSTNAME == mseas.mit.edu ]]
then {
    #qsub -q ibgpu.q -l gpu=$ngpu auto/init/sg_engine.sh
}
else {
    echo 'not on cluster; local job submission'
    source auto/init/sg_engine.sh
}
fi