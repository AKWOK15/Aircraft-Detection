from torch import nn
import torch.nn.functional as F


class DropoutRELUCNNModel(nn.Module):
    def __init__(self):
        super().__init__()  
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)   # Fewer filters
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)  # Fewer filters
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)  # Fewer filters
        self.fc1 = nn.Linear(64, 2)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(p=0.3)
    
    def forward(self, x):
        x = self.pool(F.leaky_relu(self.conv1(x)))
        x = self.pool(F.leaky_relu(self.conv2(x)))
        x = self.pool(F.leaky_relu(self.conv3(x)))
        #Sets some nodes to zero to ensure model doesn't become reliant on few nodes
        x = self.dropout(x)
        bs, _, _, _ = x.shape
        x = F.adaptive_avg_pool2d(x, 1).reshape(bs, -1)
        x = self.fc1(x)
        return x