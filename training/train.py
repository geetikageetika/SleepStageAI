import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sleep_deepsleepnet import DeepSleepNet

def train():
    print("Training SleepStageAI DeepSleepNet...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 200 epochs of length 3000 samples
    X = torch.randn(200, 1, 3000)
    y = torch.randint(0, 5, (200,))
    
    train_loader = DataLoader(TensorDataset(X, y), batch_size=16, shuffle=True)
    model = DeepSleepNet(num_classes=5).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    for epoch in range(1, 4):
        model.train()
        total_loss = 0.0
        for data, targets in train_loader:
            data, targets = data.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(data)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        print(f"Epoch {epoch}/3 - Loss: {total_loss/len(train_loader):.4f}")
        
    torch.save(model.state_dict(), "./deepsleepnet_model.pth")
    print("Saved DeepSleepNet checkpoint.")

if __name__ == "__main__":
    train()