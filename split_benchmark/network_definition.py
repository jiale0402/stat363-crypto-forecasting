from torch import nn
from torch.nn import functional as F

class ResidualBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.dilation = dilation
        self.conv = nn.Conv1d(width, width, kernel_size=2, dilation=dilation)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        hidden = self.conv(F.pad(x, (self.dilation, 0)))
        return x + self.dropout(F.relu(hidden))


class TemporalNet(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.project = nn.Conv1d(channels, 24, 1)
        self.blocks = nn.Sequential(*(ResidualBlock(24, d) for d in (1, 2, 4)))
        self.output = nn.Conv1d(24, 1, 1)

    def sequence(self, x):
        return self.output(self.blocks(self.project(x.transpose(1, 2))))[:, 0, :]

    def forward(self, x):
        return self.sequence(x)[:, -1]
