import os
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.callbacks import ModelCheckpoint

seed_everything(1)
from iox.load import loaders as _loaders
from auto.repo.git_utils import understand_env
from auto.param.default_config import *

from auto.param.default_task_config import * # add overrides
from models.sanity_check import SanityCheck, Parameters # add model selection automation
parameters = Parameters() # add overrides
model = SanityCheck(parameters)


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
wandb_logger.experiment.config.update(parameters.__dict__)
loaders = _loaders(data, batch_size=parameters.batch_size)
trainer.fit(model, train_loader=loaders[0], val_loader=loaders[1])