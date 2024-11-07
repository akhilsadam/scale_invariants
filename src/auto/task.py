import os
import repo.git_utils as gl
import logging
## logging
logFormatter = logging.Formatter("%(asctime)s [%(threadName)-12.12s] [%(levelname)-5.5s]  %(message)s")
rootLogger = logging.getLogger('auto')
rootLogger.setLevel(logging.INFO)

consoleHandler = logging.StreamHandler()
consoleHandler.setFormatter(logFormatter)
rootLogger.addHandler(consoleHandler)

logger = rootLogger
##
from param.default_config import *
from param.default_task_config import *

repo = gl.repo(strict=strict_version_checks)
version_data, source_modified_flag = gl.tag_and_version(repo, tag=strict_version_checks)
save_path = gl.get_save_path(version_data, strict_version_checks, task_name, base_save_path)
gl.save_env(save_path)

fileHandler = logging.FileHandler(f"{save_path}/version.log")
fileHandler.setFormatter(logFormatter)
logger.addHandler(fileHandler)
    
hostname = os.uname()[1]
logger.info(f'hostname: {hostname}')
info = {
    'project_name': project_name,
    'ngpu': ngpu,
    'cluster_name': cluster_name,
    'no_compute': no_compute,
    'save_path': save_path,
    'source_modified_flag': source_modified_flag,
    'version_data': version_data,
    'task_name': task_name,
    'strict_version_checks': strict_version_checks,
    'hostname': hostname
}

deploy_task(save_path)

# inside task
from templates.templates import sg_engine, Bash

with Bash(sg_engine(**info)) as sg_engine_script:

    if no_compute or (hostname != cluster_name):
        logger.info('Starting local task...')
        os.system(f'source {sg_engine_script}')
    else:
        logger.info('Starting cluster task...')
        
        os.environ["WANDB_MODE"] = "offline" # disable wandb sync  

        os.system(f'qsub {sg_engine_script}')
        logger.info('Starting services...')
        os.system(f"tmux kill-session -t {project_name}-services")
        os.system(f"tmux new -A -d -s {project_name}-services 'python3 src/auto/services/service_tmux.py; $SHELL'")  
    
    logger.info('Task submitted.')
        
