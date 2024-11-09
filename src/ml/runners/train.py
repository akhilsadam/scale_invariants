import os
import importlib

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

    wandb_logger = WandbLogger(project=config['project_name'], name=fname)
    callbacks = [
        ModelCheckpoint(
            dirpath=os.path.join(save_path,"ckpt/"),
            every_n_train_steps=config['save_frequency'],
        ),
    ]

    loaders, shapes = _loaders(config['data'], batch_size=parameters.batch_size)
    parameters.set_shapes(shapes)
    model = model.Network(parameters)
    
    if hasattr(wandb_logger.experiment.config, 'update'): # workaround for multi-gpu wandb logging
        wandb_logger.experiment.config.update(parameters.__dict__)
    
    trainer = Trainer(
        max_steps=parameters.it, accelerator="gpu", devices=config['ngpu'], logger=wandb_logger, strategy="ddp", callbacks=callbacks
    )    
    trainer.fit(model, loaders[0], loaders[1])