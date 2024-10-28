import os
import time
path = os.path.abspath(__file__)

from param.default_config import project_name
from services.wandb_sync import sync_wandb

def start():
    command = f"tmux new -A -d -s {project_name}-services 'python3 {path}services/service_tmux.py'"                                                             
    os.system(command)  
    
def loop(t=2):
    running = True
    while running:
        sync_wandb()
        running = len(os.environ.get("qstat", "")) > 0
        print(running)
        running = True
        time.sleep(t)