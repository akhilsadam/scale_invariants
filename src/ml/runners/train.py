import os
# import logging

# logger = logging.getLogger('train')

from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.callbacks import ModelCheckpoint

seed_everything(1)
from iox.load import loaders as _loaders
from utilities.repo import understand_env
from auto.param.default_config import *

from auto.param.default_task_config import * # add overrides
from models.simple_sum import SimpleSum as Network, Parameters # add model selection automation
parameters = Parameters() # add overrides


version, task, save_path = understand_env()
fname = save_path.split('/')[-1]

wandb_logger = WandbLogger(project=project_name, name=fname)
callbacks = [
    ModelCheckpoint(
        dirpath=os.path.join(save_path,"ckpt/"),
        every_n_train_steps=save_frequency,
    ),
]
trainer = Trainer(
    max_steps=parameters.it, accelerator="gpu", devices=ngpu, logger=wandb_logger, strategy="ddp", callbacks=callbacks
)

loaders, shapes = _loaders(data, batch_size=parameters.batch_size)
parameters.set_shapes(shapes)
model = Network(parameters)
wandb_logger.experiment.config.update(parameters.__dict__)
trainer.fit(model, loaders[0], loaders[1])