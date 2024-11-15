from .sine import Sine
import torch.nn as nn

act={
    'sine': Sine,
    'relu': nn.ReLU,
}