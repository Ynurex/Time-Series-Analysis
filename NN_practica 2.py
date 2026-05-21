import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import SGD
from lightning.pytorch.tuner import Tuner
import lightning as L
from torch.utils.data import DataLoader, TensorDataset
from matplotlib import pyplot as plt

class BasicLightingTrain(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.w00 = nn.Parameter(torch.tensor(1.7), requires_grad=False)
        self.b00 = nn.Parameter(torch.tensor(-0.85), requires_grad=False)
        self.w01 = nn.Parameter(torch.tensor(-40.8), requires_grad=False)
        self.w10 = nn.Parameter(torch.tensor(12.6), requires_grad=False)
        self.b10 = nn.Parameter(torch.tensor(0), requires_grad=False)
        self.w11 = nn.Parameter(torch.tensor(2.7), requires_grad=False)
        self.final_bias = nn.Parameter(torch.tensor(0.), requires_grad=True)
        self.learning_rate = 0.01  # Default learning rate

    def forward(self, input):
        input_to_top_relu = input * self.w00 + self.b00
        top_relu_output = F.relu(input_to_top_relu)
        scaled_top_relu_output = top_relu_output * self.w01
        input_to_bottom_relu = input * self.w10 + self.b10
        bottom_relu_output = F.relu(input_to_bottom_relu)
        scaled_bottom_relu_output = bottom_relu_output * self.w11
        input_to_final_relu = scaled_top_relu_output + scaled_bottom_relu_output + self.final_bias
        return F.relu(input_to_final_relu)

    def configure_optimizers(self):
        optimizer = SGD(params=self.parameters(), lr=self.learning_rate)
        return optimizer

    def training_step(self, batch, batch_idx):
        input_i, label_i = batch
        output_i = self.forward(input_i)
        loss = F.mse_loss(output_i, label_i)  # Mean Squared Error Loss
        self.log("train_loss", loss)
        return loss

# Prepare the dataset and dataloader
inputs = torch.tensor([0., 0.5, 1.]).unsqueeze(1)
labels = torch.tensor([0., 1., 0.]).unsqueeze(1)
dataset = TensorDataset(inputs, labels)
dataloader = DataLoader(dataset, batch_size=1)

# Initialize model and trainer
model = BasicLightingTrain()
trainer = L.Trainer(max_epochs=1000)

tuner = Tuner(trainer)
lr_find_results = tuner.lr_find(model, train_dataloaders=dataloader, min_lr=0.001, max_lr=1, early_stop_threshold=None)

# Suggested learning rate
new_lr = lr_find_results.suggestion()
print(f"Suggested Learning Rate: {new_lr}")

# Update the learning rate in the model
model.learning_rate = new_lr

# Train the model
trainer.fit(model, train_dataloaders=dataloader)
print(f"Final Bias: {model.final_bias.item()}")
fig = lr_find_results.plot(suggest=True)
plt.show()