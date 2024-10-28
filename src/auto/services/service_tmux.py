import os
import time

from src.auto.services.wandb_sync import sync_wandb
    
def loop(t=2):
    running = True
    while running:
        sync_wandb()
        running = len(os.environ.get("qstat", "")) > 0
        print(running)
        running = True
        time.sleep(t)
        
if __name__ == "__main__":
    loop()