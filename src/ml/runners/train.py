import os
import importlib
import logging
logger = logging.getLogger('train')

from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.callbacks import ModelCheckpoint

seed_everything(1)
from iox.load import loaders as _loaders
from utilities.repo import understand_env


def run(config):
    model = importlib.import_module(config['run_parameters']['model'])
    parameters = model.Parameters().update(**config['run_parameters']['model_parameters'])

    version, task, save_path = understand_env()
    fname = '-'.join(config['task_path'].split('/')[1:]) + f"-{config['run_id']}"
    
    logger.info(f'Logging to wandb with {fname}')
    wandb_logger = WandbLogger(project=config['project_name'], name=fname)
    logger.info(f'wandb configured')
    
    callbacks = [
        ModelCheckpoint(
            dirpath=os.path.join(save_path,"ckpt/"),
            every_n_train_steps=config['save_frequency'],
        ),
    ]

    loaders, shapes = _loaders(config['data'], batch_size=parameters.batch_size)
    parameters.set_shapes(shapes)
    model = model.Network(parameters)
    logger.info('model initialized')
    
    if hasattr(wandb_logger.experiment.config, 'update'): # workaround for multi-gpu wandb logging
        wandb_logger.experiment.config.update(parameters.__dict__)
        logger.info('wandb config updated')
        
    
    trainer = Trainer(
        max_steps=parameters.it, accelerator="gpu", devices=config['ngpu'], logger=wandb_logger, strategy="ddp", callbacks=callbacks
    )    
    logger.info('trainer initialized')
    
    trainer.fit(model, loaders[0], loaders[1])