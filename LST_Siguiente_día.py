import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from lightning.pytorch.tuner import Tuner
import lightning as L
from torch.utils.data import DataLoader, TensorDataset
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.callbacks import EarlyStopping
import os
import glob
import numpy as np
import pandas as pd

class LightningLSTM(L.LightningModule):
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout=0.2,lr=0.001):
        super(LightningLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, output_size)
        self.save_hyperparameters()
    def forward(self, x):
        x = x.view(len(x), -1, 1)
        lstm_out, _ = self.lstm(x)
        last_hidden_state = lstm_out[:, -1, :]
        output = self.fc(last_hidden_state)
        return output

    def configure_optimizers(self):
        optimizer = Adam(self.parameters(), lr=self.hparams.lr)
        return optimizer

    def training_step(self, batch, batch_idx):
        input_i, label_i = batch
        output_i = self.forward(input_i)
        loss = F.mse_loss(output_i.squeeze(), label_i)
        self.log('train_loss', loss)
        return loss

    def validation_step(self, batch, batch_idx):
        input_i, label_i = batch
        output_i = self.forward(input_i)
        val_loss = F.mse_loss(output_i.squeeze(), label_i)
        self.log('val_loss', val_loss)
        return val_loss

def create_time_windows(data, window_size):
    inputs = []
    labels = []
    for i in range(len(data) - window_size):
        inputs.append(data[i:i+window_size])
        labels.append(data[i+window_size])
    return np.array(inputs), np.array(labels)

data = pd.read_csv("market_data_final.csv")

data["AAPL_Price"] = pd.to_numeric(data["AAPL_Price"], errors='coerce')

data = data["AAPL_Price"].dropna().to_numpy(dtype=np.float64)

data = data[6050:6100]  # Ajusta según lo necesites
window_size = 10
inputs, labels = create_time_windows(data, window_size)

inputs_tensor = torch.tensor(inputs, dtype=torch.float32)
labels_tensor = torch.tensor(labels, dtype=torch.float32)

dataset = TensorDataset(inputs_tensor, labels_tensor)

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

train_dataloader = DataLoader(train_dataset, batch_size=2, shuffle=True)
val_dataloader = DataLoader(val_dataset, batch_size=2)

model = LightningLSTM(input_size=1, hidden_size=10, num_layers=2, output_size=1)

checkpoint_callback = ModelCheckpoint(
    monitor='val_loss',
    dirpath='my_checkpoints',
    filename='best_model',
    save_top_k=1,
    mode='min'
)
early_stop_callback = EarlyStopping(
    monitor='val_loss',
    patience=8,
    verbose=True,
    mode='min'
)

latest_checkpoint = checkpoint_callback.best_model_path or max(
    glob.glob('my_checkpoints/*.ckpt'), key=os.path.getctime, default=None
)
print(f"Best model or latest checkpoint: {latest_checkpoint}")

if latest_checkpoint:
    checkpoint = torch.load(latest_checkpoint)
    last_epoch = checkpoint['epoch']
    print(f"Resuming training from checkpoint: {latest_checkpoint}, starting from epoch {last_epoch + 1}")

    trainer = L.Trainer(
        max_epochs=last_epoch + 1000,
        callbacks=[checkpoint_callback,early_stop_callback],
        devices='auto',
        accelerator='auto'
    )
    tuner = Tuner(trainer)
    lr_find_results = tuner.lr_find(
        model,
        train_dataloaders=train_dataloader,
        min_lr=0.001,
        max_lr=1,
        early_stop_threshold=None
    )
    new_lr = lr_find_results.suggestion()
    model.hparams.lr = new_lr
    trainer.fit(model=model, train_dataloaders=train_dataloader, val_dataloaders=val_dataloader, ckpt_path=latest_checkpoint)
else:
    print("No checkpoint found. Starting training from scratch.")
    trainer = L.Trainer(
        max_epochs=1000,
        callbacks=[checkpoint_callback,early_stop_callback],
        devices='auto',
        accelerator='auto'
    )
    tuner = Tuner(trainer)
    lr_find_results = tuner.lr_find(
        model,
        train_dataloaders=train_dataloader,
        min_lr=0.001,
        max_lr=1,
        early_stop_threshold=None
    )
    new_lr = lr_find_results.suggestion()
    model.hparams.lr = new_lr
    trainer.fit(model=model, train_dataloaders=train_dataloader, val_dataloaders=val_dataloader)

device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
model = LightningLSTM.load_from_checkpoint(checkpoint_callback.best_model_path)
model.to(device)
model.eval()
#Modelo que evalúa el día siguiente en base a una ventana de tiempo (días de datos que se toman para predecir el día siguiente