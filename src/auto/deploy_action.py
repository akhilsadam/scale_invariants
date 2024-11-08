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
version, action, save_path = gl.get_save_path(version_data, strict_version_checks, action_name, base_save_path)
gl.save_env(version, action, save_path)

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
    'code_path': os.path.join(save_path,'code'),
    'scripts_path': os.path.join(save_path,'scripts'),
    'source_modified_flag': source_modified_flag,
    'version_data': version_data,
    'action_name': action_name,
    'strict_version_checks': strict_version_checks,
    'hostname': hostname
}
os.makedirs(info['code_path'], exist_ok=True)
os.makedirs(info['scripts_path'], exist_ok=True)


# set up all runs for this task # TODO

task_info = info.copy()
task_info['action_name'] = action_name
task_info['task_path'] = os.path.join(save_path, action_name)


# copy all code to task folder
os.system(f'cp -r src/ml/* {task_info["code_path"]}')

# deploy_task(save_path)

# now start each run
run_id = 0 # hardcode for now
run = os.path.join(task_info['code_path'],'actions/runners/train.py')

run_info = task_info.copy()
task_path = run_info['task_path']
run_info['save_path'] = os.path.join(task_path, str(run_id))
os.makedirs(run_info['save_path'], exist_ok=True)

sg_engine_script = os.path.join(run_info['scripts_path'], f'sg_engine_{run_id}.sh')

# from deploy_runner import deploy_runner

# deploy_runner(run, **run_info)

from templates.templates import sg_engine, Bash, single_run

with Bash(sg_engine_script, sg_engine(**run_info, run_commands=single_run(run), log_file=f'{run_info["save_path"]}/log.txt')):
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
        
