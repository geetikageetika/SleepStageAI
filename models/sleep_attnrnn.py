import torch
import torch.nn as nn

class SleepAttentionRNN(nn.Module):
    def __init__(self, input_dim=6, hidden_dim=32, num_classes=5):
        super(SleepAttentionRNN, self).__init__()
        self.rnn = nn.GRU(input_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * 2, 16),
            nn.Tanh(),
            nn.Linear(16, 1)
        )
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        # Input shape: [Batch, SeqLen, InputDim]
        rnn_out, _ = self.rnn(x) # [Batch, SeqLen, Hidden*2]
        
        # Self-attention weights
        weights = torch.softmax(self.attention(rnn_out), dim=1) # [Batch, SeqLen, 1]
        context = torch.sum(rnn_out * weights, dim=1) # [Batch, Hidden*2]
        
        return self.fc(context)