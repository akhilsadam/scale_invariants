#!/bin/bash
su - $1 <<!
$2
user=$whoami
echo $whoami
cd $PWD/../../../
if [ ! -d "j-runtime" ]; then
    echo "Creating symbolic link to jupyter runtime directory"
    ln -s /home/$1/.local/share/jupyter/runtime/ j-runtime
    chmod a+rx /home/$1/.local/share/jupyter/runtime/
    chmod a+rx j-runtime
fi
make -B jupyter
!