import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import tqdm, datasets
from torch.nn.utils.rnn import pad_sequence
import spacy

#Encoder class
class Encoder(nn.Module):
  def __init__(self, embedding_dim, input_dim, hidden_size, dropout, num_layers):
    super(Encoder, self).__init__()
    self.hidden_size = hidden_size
    self.num_layers = num_layers
    #storing dropout
    self.dropout = nn.Dropout(dropout)
    self.embedding = nn.Embedding(input_dim, embedding_dim)
    #bilstm layer
    self.lstm  = nn.LSTM(embedding_dim, hidden_size, num_layers=num_layers, dropout = dropout, bidirectional = True)

  def forward(self, src):
    embedded = self.dropout(self.embedding(src))
    out, (hidden, cell) = self.lstm(embedded)
    return hidden, cell

#Decoder class
class Decoder(nn.Module):
  def __init__(self, embedding_dim, output_dim, hidden_size, dropout, num_layers):
    super(self, Decoder).__init__()
    self.hidden_size = hidden_size
    self.output_dim = output_dim
    self.num_layers = num_layers
    self.dropout= nn.Dropout(dropout)
    self.embedding = nn.Embedding(output_dim, embedding_dim)
    self.lstm = nn.LSTM(embedding_dim, hidden_size, num_layers=num_layers, bidirectional=True, dropout = dropout, )
    #Raw logits that pass into crossentropyloss
    self.fc = nn.Linear(2*hidden_size, output_dim) #since bilstm is used therefore in_features = 2*hidden_size

  def forward(self,input_token, hidden, cell):
    #Dimensioning input token according to lstm requirement = [seq_length, batch_size]
    input_token = input_token.unsqueeze(0)
    embedded = self.dropout(self.embedding(input_token))
    output, (hidden, cell) = self.lstm(embedded, (hidden, cell))
    prediction = self.fc(output.squeeze(0))
    return prediction, hidden, cell
