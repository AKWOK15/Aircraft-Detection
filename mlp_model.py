from torch import nn
import torch.nn.functional as F

class MLPModel(nn.Module):
    def __init__(self, input_size=3*256*256, hidden_size=512, num_classes=2):
        super().__init__()
        
        # Flatten layer (not trainable, just reshapes)
        self.flatten = nn.Flatten()
        
        # Multi-layer perceptron layers
        self.fc1 = nn.Linear(input_size, hidden_size)  # Input to hidden
        self.fc2 = nn.Linear(hidden_size, 256)         # Hidden layer 2
        self.fc3 = nn.Linear(256, num_classes)         # Hidden to output
        
        self.dropout = nn.Dropout(0.5)
    
    def forward(self, x):
        # x shape: [batch_size, channels, height, width]
        print(f'Input shape: {x.shape}')
        
        # Flatten: [batch_size, channels*height*width]
        x = self.flatten(x)
        print(f'After flatten: {x.shape}')
        
        # First layer with ReLU
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        
        # Second layer with ReLU
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        
        # Output layer (no activation - CrossEntropyLoss handles this)
        x = self.fc3(x)
        print(f'Output shape: {x.shape}')
        
        return x