import torch
import torch.nn as nn
import torch.nn.functional as F
from lightning.pytorch.demos import LightningLSTM
from torch.optim import Adam
from lightning.pytorch.tuner import Tuner
import lightning as L
from torch.utils.data import DataLoader, TensorDataset
from lightning.pytorch.callbacks import ModelCheckpoint
import os
import glob
class LightningLSTM(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1,hidden_size=1)
    def forward(self,x):
        input_trans=x.view(len(x),1)
        lstm_out,_ = self.lstm(input_trans)
        return lstm_out[-1]
    def configure_optimizers(self):
        optimizer = Adam(self.parameters(), lr=0.1)
        return optimizer
    def training_step(self, batch, batch_idx):
        input_i, label_i = batch
        output_i = self.forward(input_i[0])
        loss = torch.nn.functional.mse_loss(output_i, label_i)
        self.log('train_loss', loss)
        if (label_i == 0):
            self.log("out_0", output_i)
        else:
            self.log("out_1", output_i)
        return loss

model = LightningLSTM()
checkpoint_callback = ModelCheckpoint(
    monitor='train_loss',
    dirpath='my_checkpoints',
    filename='best_model',
    save_top_k=1,
    mode='min'
)
inputs = torch.tensor([[0., 0.5, 0.25, 1.], [1., 0.5, 0.25, 1.]])
labels = torch.tensor([0., 1.])
dataset = TensorDataset(inputs, labels)
dataloader = DataLoader(dataset, batch_size=1)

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
        callbacks=[checkpoint_callback],
        devices='auto',
        accelerator='auto'
    )
    trainer.fit(model=LightningLSTM(), train_dataloaders=dataloader, ckpt_path=latest_checkpoint)
else:
    print("No checkpoint found. Starting training from scratch.")
    trainer = L.Trainer(
        max_epochs=300,
        callbacks=[checkpoint_callback],
        log_every_n_steps=2,
        devices='auto',
        accelerator='auto'
    )
    trainer.fit(model=LightningLSTM(), train_dataloaders=dataloader)

device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
model = LightningLSTM.load_from_checkpoint(checkpoint_callback.best_model_path)
model.to(device)
model.eval()

input_a = torch.tensor([0., 0.5, 0.25, 1.]).to(device)
input_b = torch.tensor([1., 0.5, 0.25, 1.]).to(device)

print("Company A: Observed = 0, Predicted = ", model(input_a).item())
print("Company B: Observed = 1, Predicted = ", model(input_b).item())


