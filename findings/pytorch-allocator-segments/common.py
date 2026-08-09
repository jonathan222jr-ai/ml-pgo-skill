import torch, torch.nn as nn, torch.optim as optim
device = torch.device("cuda")
class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1, self.relu1 = nn.Linear(1024, 512), nn.ReLU()
        self.fc2, self.relu2 = nn.Linear(512, 256), nn.ReLU()
        self.fc3 = nn.Linear(256, 10)
    def forward(self, x):
        return self.fc3(self.relu2(self.fc2(self.relu1(self.fc1(x)))))
