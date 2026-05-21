import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from lightning.pytorch.tuner import Tuner
import lightning as L
from torch.utils.data import DataLoader, TensorDataset
from matplotlib import pyplot as plt
from lightning.pytorch.callbacks import ModelCheckpoint
import os
import glob
class LSTMbyHand(L.LightningModule):
    def __init__(self):
        super().__init__()
        mean = torch.tensor(0.0)
        std = torch.tensor(1.0)
        self.wlr1= nn.Parameter(torch.normal(mean=mean,std=std),requires_grad=True)
        self.wlr2 = nn.Parameter(torch.normal(mean=mean,std=std),requires_grad=True)
        self.blr1=nn.Parameter(torch.tensor(0.),requires_grad=True)

        self.wpr1=nn.Parameter(torch.normal(mean=mean,std=std),requires_grad=True)
        self.wpr2=nn.Parameter(torch.normal(mean=mean,std=std),requires_grad=True)
        self.bpr1=nn.Parameter(torch.tensor(0.),requires_grad=True)

        self.wp1=nn.Parameter(torch.normal(mean=mean,std=std),requires_grad=True)
        self.wp2=nn.Parameter(torch.normal(mean=mean,std=std),requires_grad=True)
        self.bp1=nn.Parameter(torch.tensor(0.),requires_grad=True)

        self.wo1=nn.Parameter(torch.normal(mean=mean,std=std),requires_grad=True)
        self.wo2=nn.Parameter(torch.normal(mean=mean,std=std),requires_grad=True)
        self.bo1=nn.Parameter(torch.tensor(0.),requires_grad=True)
    def lstm_unit(self,input,long,short):
        long_per = torch.sigmoid((short*self.wlr1)+(input*self.wlr2)+self.blr1)
        pot_mem = torch.sigmoid((short*self.wpr1)+(input*self.wpr2)+self.bpr1)
        port_long = torch.tanh((short*self.wp1)+(input*self.wp2)+self.bp1)
        update_long = ((long*long_per)+(pot_mem*port_long))
        output_perc = torch.sigmoid((short*self.wo1)+(input*self.wo2)+self.bo1)
        updated_short = torch.tanh(update_long)*output_perc
        return [update_long,updated_short]
    def forward(self, input):
        long=0
        short=0
        day1=input[0]
        day2=input[1]
        day3=input[2]
        day4=input[3]
        long, short = self.lstm_unit(day1,long,short)
        long, short = self.lstm_unit(day2,long,short)
        long, short = self.lstm_unit(day3,long,short)
        long, short = self.lstm_unit(day4,long,short)
        return short
    def configure_optimizers(self):
        return Adam(self.parameters())
    def training_step(self, batch, batch_idx):
        input_i,label_i = batch
        output_i=self.forward(input_i[0])
        loss = torch.nn.functional.mse_loss(output_i,label_i)
        self.log('train_loss',loss)
        if (label_i==0):
            self.log("out_0",output_i)
        else:
            self.log("out_1",output_i)
        return loss

model = LSTMbyHand()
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
        callbacks=[checkpoint_callback]
    )
    trainer.fit(model=LSTMbyHand(), train_dataloaders=dataloader, ckpt_path=latest_checkpoint)
else:
    print("No checkpoint found. Starting training from scratch.")
    trainer = L.Trainer(
        max_epochs=1000,
        callbacks=[checkpoint_callback]
    )
    trainer.fit(model=LSTMbyHand(), train_dataloaders=dataloader)

model = LSTMbyHand.load_from_checkpoint(checkpoint_callback.best_model_path)
print("Company A: Observed = 0, Predicted = ", model(torch.tensor([0., 0.5, 0.25, 1.])).item())
print("Company B: Observed = 1, Predicted = ", model(torch.tensor([1., 0.5, 0.25, 1.])).item())


