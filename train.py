import torch
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset
from nssm_model import SimpleNSSM
import torch.nn as nn
import torch.optim as optim

df = pd.read_csv("dataset.csv")
scaler = MinMaxScaler()
scaled = scaler.fit_transform(df.drop("time", axis=1))

X, y = [], []
window = 20
for i in range(len(scaled)-window):
    X.append(scaled[i:i+window])
    y.append(scaled[i+window][0])

X = np.array(X)
y = np.array(y)

tensor_x = torch.tensor(X, dtype=torch.float32)
tensor_y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)

loader = DataLoader(TensorDataset(tensor_x, tensor_y), batch_size=32, shuffle=True)

model = SimpleNSSM()
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

for epoch in range(20):
    for batch_x, batch_y in loader:
        pred = model(batch_x)
        loss = criterion(pred[:, -1], batch_y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print("Epoch:", epoch+1, "Loss:", loss.item())
