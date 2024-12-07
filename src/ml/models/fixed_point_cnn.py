import torch.nn as nn

from models.blocks.FP_CNN_AE import FP_CNN_AE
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
        self.crit = L2_Kernel_EMD(kernel_size=10)
        self.vcrit = nn.MSELoss() 
         
        self.cnn_channels = 20
        self.latent_channels = 120
        self.kernel_size = 5
        self.n_layers = 1
        self.act = nn.ReLU
        self.train_w_entropy = False
        self.reg = 0.01
        
class Network(NetInterface, LightningModule):
    def __init__(self, param: DefaultParameters):
        """method used to define our model parameters"""
        super().__init__(param)

        self.model = FP_CNN_AE(in_channels=param.in_channels, 
                            cnn_chan=param.cnn_channels,
                            latent_channels=param.latent_channels,
                            kernel_size=param.kernel_size,
                            n_repeat=param.n_layers,
                            act=param.act)
        
        self.train_w_entropy = param.train_w_entropy
        self.reg = param.reg
        
        self.save_hyperparameters() # save hyper-parameters to self.hparams (auto-logged by W&B)
        
    def forward(self, x):
        x, args = self.model.forward(x)
        return x
    
    def training_step(self, batch, batch_idx):
        x = batch
        x_hat, args = self.model.forward(x)
        for k, v in args.items():
            self.log(k, v.item())
        
        loss = self.param.crit(x_hat, x)
        if self.train_w_entropy:
            loss = loss + self.reg * args['latent_entropy']
            
        # Log loss and metric
        self.log("train_loss", loss)
        return loss