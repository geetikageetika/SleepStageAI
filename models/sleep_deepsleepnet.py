import torch
import torch.nn as nn

class DeepSleepNet(nn.Module):
    """
    A structured simplified version of DeepSleepNet containing:
    1) CNN branch for representation learning.
    2) BiLSTM branch for sequential sleep stage learning.
    """
    def __init__(self, input_len=3000, num_classes=5):
        super(DeepSleepNet, self).__init__()
        # CNN representation branch
        self.cnn = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=50, stride=6, padding=25),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(4),
            nn.Dropout(0.2),
            
            nn.Conv1d(64, 128, kernel_size=8, stride=1, padding=4),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(16)
        )
        # Sequence LSTM branch
        self.lstm = nn.LSTM(128 * 16, 128, batch_first=True, bidirectional=True)
        self.fc = nn.Sequential(
            nn.Linear(128 * 2, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        if len(x.shape) == 2:
            x = x.unsqueeze(1) # [Batch, Channels=1, Length]
        features = self.cnn(x)
        features = features.view(features.size(0), -1) # Flatten
        
        # Prepare for LSTM [Batch, SeqLen=1, Features]
        lstm_out, _ = self.lstm(features.unsqueeze(1))
        lstm_out = lstm_out.squeeze(1)
        return self.fc(lstm_out)