import logging, os
# from deploy.util import pretty #TODO
logger = logging.getLogger('task')

run_info_file = 'run_parameters.py'

def deploy_task(task_info, system):
    
    task_info['task_path'] = os.path.join(task_info['save_path'], task_info['task_name'])

    # copy all code to task folder
    os.system(f'cp -r src/ml/* {task_info["code_path"]}')

    if task_info['task_parameters'] == {}:
        deploy_run(task_info, 0, system)
    else:
        raise ValueError('Scanning over task parameters is not yet implemented.')
        # TODO define scans
        system['task_parameters'] = {}
        for i, run_parameter_overrides in scans:
            run_info = task_info.copy()
            run_info['run_parameters'].update(run_parameter_overrides)
            deploy_run(run_info, i, system)
            


def deploy_run(run_info, run_id, system):
    # now start each run
    run = run_info['task_type']
    runner = os.path.join(run_info['code_path'],'__init__.py')

    task_path = run_info['task_path']
    run_info['save_path'] = os.path.join(task_path, str(run_id))
    os.makedirs(run_info['save_path'], exist_ok=True)

    sg_engine_script = os.path.join(run_info['scripts_path'], f'sg_engine_{run_id}.sh')
    
    with open(run_info['save_path'] + '/' + run_info_file, 'w') as f:
        f.write(f'system={str(system)}')

    from templates.templates import sg_engine, Bash, single_run

    logfile = f'{run_info["save_path"]}/log.txt'
    with Bash(sg_engine_script, sg_engine(**run_info, run_commands=single_run(run, runner, logfile), logfile=logfile)):
        if run_info['no_compute'] or (run_info['hostname'] != run_info['cluster_name']):
            logger.info('Starting local task...')
            os.system(f'source {sg_engine_script}')
        else:
            logger.info('Starting cluster task...')
            
            os.environ["WANDB_MODE"] = "offline" # disable wandb sync  

            os.system(f'qsub {sg_engine_script}')
            logger.info('Starting services...')
            os.system(f"tmux kill-session -t {run_info['project_name']}-services")
            os.system(f"tmux new -A -d -s {run_info['project_name']}-services 'python3 src/auto/services/service_tmux.py; $SHELL'")  
        
        logger.info('Task submitted.')
            