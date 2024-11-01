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
print(cluster_name, no_compute)
if no_compute or (hostname != cluster_name):
    logger.info('Starting local task...')
    os.system('source src/auto/init/sg_engine.sh')
elif strict_version_checks:
    logger.info('Strict version checks enabled. Starting cluster task...')
    
    os.environ["WANDB_MODE"] = "offline" # disable wandb sync  

    os.system(f'qsub -l gpu={ngpu} src/auto/init/sg_engine.sh')
    logger.info('Starting services...')
    os.system(f"tmux kill-session -t {project_name}-services")
    os.system(f"tmux new -A -d -s {project_name}-services 'python3 src/auto/services/service_tmux.py; $SHELL'")  
    
