import torch.nn as nn

from parameters.parameter import DefaultParameters
from models.interface import NetInterface
from lightning.pytorch import LightningModule

# DOES NOT WORK

from models.layers.low_precision_base2 import IntegerQuantization

class Parameters(DefaultParameters): # default parameters for the model
    def __init__(self):
        super().__init__()
        self.train = False
        self.lr = 0.025
        self.it = 4000
        self.batch_size = 12
        self.crit = nn.MSELoss()
        self.vcrit = nn.MSELoss()
        
class Network(NetInterface, LightningModule):
    def __init__(self, param: DefaultParameters):
        """method used to define our model parameters"""
        super().__init__(param)
        
        self.quant = IntegerQuantization()
        
        self.save_hyperparameters() # save hyper-parameters to self.hparams (auto-logged by W&B)

    def forward(self, x):
        return self.quant(x)