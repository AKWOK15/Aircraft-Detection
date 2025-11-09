from torch import nn
import torch.nn.functional as F


class V2LeakyRELUCNNModel(nn.Module):
    def __init__(self):
        super().__init__()  
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)   
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)  
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)  
        self.conv4 = nn.Conv2d(64, 128, 3, padding=1)  
        self.fc1 = nn.Linear(128, 2)
        self.pool = nn.MaxPool2d(2, 2)
    
    def forward(self, x):
        x = self.pool(F.leaky_relu(self.conv1(x)))
        x = self.pool(F.leaky_relu(self.conv2(x)))
        x = self.pool(F.leaky_relu(self.conv3(x)))
        x = self.pool(F.leaky_relu(self.conv4(x)))
        bs, _, _, _ = x.shape
        x = F.adaptive_avg_pool2d(x, 1).reshape(bs, -1)
        x = self.fc1(x)
        return x