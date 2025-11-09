from torch import nn
import torch.nn.functional as F
#nn.module is base class for all neural network modules
#Convolutional neural network is model designed to process data that has grids like images

class TANHCNNModel(nn.Module):
    def __init__(self):
        ##calling nn.Module constructor 
#         ##has essential setup code that registers layers, tracks parameters, etc
        super().__init__()  
#         #in channels is 3, out channels is 32, kernel is 5x5
#         #Kenrel doesn't know its vlaues intiially, they're randomly initialized and then learned over time
#         #Creates 32 filters, each 3 channels deep 
#         #one filter, which looks at all input channels simultaenously, but creates one output channel 
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)   # Fewer filters
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)  # Fewer filters
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)  # Fewer filters
        self.fc1 = nn.Linear(64, 2)
        self.pool = nn.MaxPool2d(2, 2)
    
    def forward(self, x):
        x = self.pool(F.tanh(self.conv1(x)))
        x = self.pool(F.tanh(self.conv2(x)))
        x = self.pool(F.tanh(self.conv3(x)))
        bs, _, _, _ = x.shape
        x = F.adaptive_avg_pool2d(x, 1).reshape(bs, -1)
        x = self.fc1(x)
        return x