import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset

import lightning as L

token_to_id = {'what':0, 'is':1,'Ynu':2,'Awesome':3,'<EOS>':4,}
id_to_token = dict(map(reversed, token_to_id.items()))
inputs = torch.tensor([[token_to_id["what"],
                        token_to_id["is"],
                        token_to_id["Ynu"],
                        token_to_id["<EOS>"],
                        token_to_id["Awesome"]],
                       [token_to_id["Ynu"],
                        token_to_id["is"],
                        token_to_id["what"],
                        token_to_id["<EOS>"],
                        token_to_id["Awesome"]]])
labels = torch.tensor([[token_to_id["is"],
                        token_to_id["Ynu"],
                        token_to_id["<EOS>"],
                        token_to_id["Awesome"],
                        token_to_id["<EOS>"]],

                       [token_to_id["is"],
                        token_to_id["what"],
                        token_to_id["<EOS>"],
                        token_to_id["Awesome"],
                        token_to_id["<EOS>"]]])
dataset = TensorDataset(inputs, labels)
dataloader = DataLoader(dataset)
class PositionalEncoding(nn.Module):
    def __init__(self, d_model=2, max_len=6):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(start=0, end=max_len, dtype=torch.float).unsqueeze(1)
        embedding_index = torch.arange(start=0, end=d_model,step=2).float()
        div_term = 1/torch.tensor(10000.0)**(embedding_index.float()/d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)
    def forward(self,word_embeddings):
        return word_embeddings+self.pe[:word_embeddings.size(0),:]
class Attention(nn.Module):
    def __init__(self, d_model=2):
        super().__init__()
        self.W_q=nn.Linear(d_model,d_model,bias=False)
        self.W_k=nn.Linear(d_model,d_model,bias=False)
        self.W_v=nn.Linear(d_model,d_model,bias=False)
        self.row_dim=0
        self.col_dim=1
    def forward(self,Q,K,V,mask=None):
        q=self.W_q(Q)
        k=self.W_k(K)
        v=self.W_v(V)
        sim = torch.matmul(q,k.transpose(dim0=self.row_dim,dim1=self.col_dim))
        scaled_sims = sim /torch.tensor(k.size(self.col_dim)**0.5)
        if mask is not None:
            mask = mask.to(scaled_sims.device)
            scaled_sims = scaled_sims.masked_fill(mask=mask,value=-1e9)
        attention_percents = F.softmax(scaled_sims, dim=self.col_dim)
        attention_scores = torch.matmul(attention_percents,v)
        return attention_scores
class Decoder(L.LightningModule):
    def __init__(self, n_tokens=4,d_model=2,max_len=6):
        super().__init__()
        self.we=nn.Embedding(n_tokens,d_model)
        self.pe=PositionalEncoding(d_model,max_len)
        self.self_attention=Attention(d_model)
        self.fc_layer = nn.Linear(d_model,n_tokens)
        self.loss=nn.CrossEntropyLoss()
    def forward(self, token_ids):
        word_embeddings = self.we(token_ids)
        pe = self.pe(word_embeddings)
        mask=torch.tril(torch.ones(token_ids.size(dim=0), token_ids.size(dim=0)))
        mask = mask == 0
        self_attention_scores = self.self_attention(pe,pe,pe,mask=mask)
        residual = pe+self_attention_scores
        fc_out = self.fc_layer(residual)
        return fc_out
    def configure_optimizers(self):
        return Adam(self.parameters(), lr=0.1)
    def training_step(self, batch, batch_idx):
        x, y = batch
        output = self.forward(x[0])
        loss = self.loss(output, y[0])
        return loss

model = Decoder(n_tokens=len(token_to_id),d_model=2,max_len=6)
trainer = L.Trainer(max_epochs=30)
trainer.fit(model,dataloader)
model_input = torch.tensor([token_to_id['Ynu'],
                            token_to_id['is'],
                            token_to_id['what'],
                            token_to_id['<EOS>'],])
input_length = model_input.size(dim=0)
predictions = model(model_input)
predicted_id=torch.tensor([torch.argmax(predictions[-1,:])])
predicted_ids = predicted_id
max_length= 6
for i in range(input_length,max_length):
    if (predicted_id == token_to_id['<EOS>']):
        break
    model_input = torch.cat((model_input,predicted_id))
    predictions = model(model_input)
    predicted_id = torch.tensor([torch.argmax(predictions[-1,:])])
    predicted_ids = torch.cat((predicted_ids,predicted_id))
print("Predicted tokens: \n")
for id in predicted_ids:
    print("\t", id_to_token[id.item()])