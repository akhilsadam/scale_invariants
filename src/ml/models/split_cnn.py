import torch.nn as nn

from models.blocks.Split_AE import Split_AE
from models.loss.EMD import L2_Kernel_EMD

from parameters.parameter import DefaultParameters
from models.interface import NetInterface
from lightning.pytorch import LightningModule

class Parameters(DefaultParameters): # default parameters for the model
    def __init__(self):
        super().__init__()
        self.train = False
        self.lr = 0.01
        self.it = 4000
        self.batch_size = 48
        self.crit = L2_Kernel_EMD(kernel_size=5)
        self.vcrit = nn.MSELoss() 
         
        self.cnn_channels = 20
        self.latent_channels = 120
        self.kernel_size = 5
        self.n_layers = 1
        self.act = nn.ReLU
        
class Network(NetInterface, LightningModule):
    def __init__(self, param: DefaultParameters):
        """method used to define our model parameters"""
        super().__init__(param)

        self.model = Split_AE(in_channels=param.in_channels, 
                            cnn_chan=param.cnn_channels,
                            latent_channels=param.latent_channels,
                            kernel_size=param.kernel_size,
                            n_layers=param.n_layers,
                            act=param.act)
        
        self.save_hyperparameters() # save hyper-parameters to self.hparams (auto-logged by W&B)

    def forward(self, x):
        return self.model.forward(x)