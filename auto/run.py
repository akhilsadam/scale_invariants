import os
import repo.git_utils as gl
from settings import *
import logging
logger = logging.getLogger('RUN')

strict = False # TODO move to external config

if strict:
    repo = gl.repo(os.getcwd())
    version_data, source_modified_flag = gl.tag_and_version(repo)
    
hostname = os.environ.get('hostname', '')
logger.info(f'hostname: {hostname}')

if hostname is not cluster_name or no_compute:
    os.system('source auto/init/sg_engine.sh')
else:
    os.system(f'qsub -q ibgpu.q -l gpu={ngpu} auto/init/sg_engine.sh')
