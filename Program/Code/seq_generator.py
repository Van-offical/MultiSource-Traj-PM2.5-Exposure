from tqdm import tqdm
import numpy as np
import pickle
import torch
import random
import argparse
import math
import torch.nn as nn
import pandas as pd
from collections import Counter
from torch.utils.data import Dataset, DataLoader
from torch.nn import Transformer
import torch.optim as optim

# Define a class for time-based dataset
class Timeset():
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        """Returns the number of samples in the dataset"""
        return len(self.dataset)
    
    def __getitem__(self, index):
        """Returns the index-th sample from the dataset; input variables first, output variables last"""
        return (torch.tensor(self.dataset[index]), 
                torch.tensor(self.dataset[index][:-1]),
                torch.tensor(self.dataset[index][1:]))

# Define a class for the main dataset
class Dataset():
    def __init__(self, dataset):
        # 维护序列ID信息，确保序列与其ID始终对应
        self.sequence_ids = [seq[0] for seq in dataset]  # 提取每个序列的user_id
        
        # 跳过第一列user_id，只处理活动序列数据
        activity_sequences = [seq[1:] for seq in dataset]
        self.words = np.ravel(np.array(activity_sequences))
        self.uniq_words = self.get_uniq_words()
        
        # Create mappings from word to index and vice versa
        self.index_to_word = {index: word for index, word in enumerate(self.uniq_words)}
        self.word_to_index = {word: index for index, word in enumerate(self.uniq_words)}

        # Convert dataset to index sequences（跳过第一列user_id）
        self.words_indexes = [[self.word_to_index[w] for w in activity] for activity in activity_sequences]

    def get_uniq_words(self):
        word_counts = Counter(self.words)
        return sorted(word_counts, key=word_counts.get, reverse=True)
    
    def __len__(self):
        """Returns the number of samples in the dataset"""
        return len(self.words_indexes)
    
    def __getitem__(self, index):
        """Returns the index-th sample from the dataset; input variables first, output variables last"""
        return (torch.tensor(self.words_indexes[index]),
                torch.tensor(self.words_indexes[index][:-1]),
                torch.tensor(self.words_indexes[index][1:]))
    
    def get_sequence_id(self, index):
        """Returns the user_id corresponding to the sequence at the given index"""
        return self.sequence_ids[index]
    
    def get_sequence_ids(self):
        """Returns all sequence IDs"""
        return self.sequence_ids

# Define positional encoding for the Transformer model
class PositionalEncoding(nn.Module):
    "Implement the positional encoding function."

    def __init__(self, d_model, dropout, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Initialize the positional encoding matrix of shape (max_len, d_model)
        pe = torch.zeros(max_len, d_model)
        # Initialize a tensor [[0, 1, 2, 3, ...]]
        position = torch.arange(0, max_len).unsqueeze(1)
        # Calculate the values for sine and cosine terms used in the positional encoding
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model)
        )
        # Compute PE(pos, 2i)
        pe[:, 0::2] = torch.sin(position * div_term)
        # Compute PE(pos, 2i+1)
        pe[:, 1::2] = torch.cos(position * div_term)
        # Add a batch dimension for easier calculation
        pe = pe.unsqueeze(0)
        # Register the positional encoding tensor as a buffer (non-parameter tensor)
        self.register_buffer("pe", pe)

    def forward(self, x):
        """
        x: the input tensor after embedding, e.g., (1, 7, 128) where batch size is 1, 7 words, and word dimension is 128
        """
        # Add the positional encoding to the input tensor.
        x = x + self.pe[:, : x.size(1)].requires_grad_(False)
        return self.dropout(x)

# Define the Transformer model
class Model(Transformer):
    def __init__(self, dataset, n_vocab, device='cuda'):
        super(Model, self).__init__(
            d_model=512, # Input and output dimensions
            nhead=8, # Number of attention heads
            num_encoder_layers=3, # Number of encoder layers
            num_decoder_layers=3, # Number of decoder layers
            dim_feedforward=1024, # Dimension of the feedforward network
            dropout=0.2, # Dropout rate
            batch_first=True
        )
        self.device = device
        self.loc_dim = 256
        self.tim_dim = 256
        
        # Initialize embedding matrices
        self.emb_loc = nn.Embedding(num_embeddings=n_vocab, embedding_dim=self.loc_dim)
        self.emb_tim = nn.Embedding(num_embeddings=168, embedding_dim=self.tim_dim)
        
        # Define positional encoding
        self.positional_encoding = PositionalEncoding(d_model=512, dropout=0.2)
        
        self.fc = nn.Linear(self.d_model, n_vocab) # Fully connected layer
    
    def forward(self, src_loc, src_tim, tgt_loc, tgt_tim, src_mask=None, tgt_mask=None):
        # 设置设备
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        
        # Ensure time sequences match the length of location sequences
        # For source sequence (encoder input)
        if src_tim.size(1) != src_loc.size(1):
            if src_tim.size(1) > src_loc.size(1):
                src_tim = src_tim[:, :src_loc.size(1)]
            else:
                # Pad src_tim to match src_loc length
                pad_len = src_loc.size(1) - src_tim.size(1)
                src_tim = torch.cat([src_tim, src_tim[:, -pad_len:]], dim=1)
        
        # For target sequence (decoder input)
        if tgt_tim.size(1) != tgt_loc.size(1):
            if tgt_tim.size(1) > tgt_loc.size(1):
                tgt_tim = tgt_tim[:, :tgt_loc.size(1)]
            else:
                # Pad tgt_tim to match tgt_loc length
                pad_len = tgt_loc.size(1) - tgt_tim.size(1)
                tgt_tim = torch.cat([tgt_tim, tgt_tim[:, -pad_len:]], dim=1)
        
        # Embedding
        # src_loc: [batch_size, src_len] -> [batch_size, src_len, loc_dim]
        src_loc_emb = self.emb_loc(src_loc)
        # src_tim: [batch_size, src_len] -> [batch_size, src_len, tim_dim]
        src_tim_emb = self.emb_tim(src_tim)
        # Concatenate: [batch_size, src_len, loc_dim + tim_dim]
        src = torch.cat((src_loc_emb, src_tim_emb), dim=-1)

        # tgt_loc: [batch_size, tgt_len] -> [batch_size, tgt_len, loc_dim]
        tgt_loc_emb = self.emb_loc(tgt_loc)
        # tgt_tim: [batch_size, tgt_len] -> [batch_size, tgt_len, tim_dim]
        tgt_tim_emb = self.emb_tim(tgt_tim)
        # Concatenate: [batch_size, tgt_len, loc_dim + tim_dim]
        tgt = torch.cat((tgt_loc_emb, tgt_tim_emb), dim=-1)

        # Add positional information to src and tgt tokens
        src = self.positional_encoding(src)
        tgt = self.positional_encoding(tgt)
        
        # Generate target mask
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt.size(1)).to(device)
        
        # Transformer encoding-decoding
        output = super(Model, self).forward(src, tgt, src_mask=src_mask, tgt_mask=tgt_mask)
        
        # Fully connected layer
        output = self.fc(output)
        
        return output

class SequenceGenerator:
    def __init__(self, activity_set, n_vocab, device='cuda'):
        self.activity_set = activity_set
        self.n_vocab = n_vocab
        self.device = device
        
    # 创建序列生成器
    def train(self, dataset, tim, model, args):

        """训练模型"""
        # 设置设备
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        
        model.train()

        # Split the dataset into training and validation sets
        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

        # Create data loaders
        train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, drop_last=True)
        val_dataloader = DataLoader(val_dataset, batch_size=args.batch_size, drop_last=True)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.0001)
        
        timeloader = DataLoader(tim, batch_size=args.batch_size)
        src_tim = next(iter(timeloader))[0]
        src_tim = src_tim.to(device)

        tgt_tim = next(iter(timeloader))[1]
        tgt_tim = tgt_tim.to(device)
        
        # Early stopping parameters
        patience = 20 # Number of allowed epochs without improvement on validation set
        min_delta = 1e-6 # Minimum threshold for improvement
        best_loss = float('inf') # Record the best validation loss
        best_model = None # Record the best model parameters
        
        for epoch in range(args.max_epochs):
            
            # Training mode
            model.train()
            train_loss = 0 # Record training set loss
            
            for batch, (x, y, z) in enumerate(train_dataloader):
                x = x.to(device)
                y = y.to(device)
                z = z.to(device)

                optimizer.zero_grad()

                z_pred = model(x, src_tim, y, tgt_tim)
                loss = criterion(z_pred.transpose(1, 2), z)

                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                
            train_loss /= len(train_dataloader) # Compute average training set loss
            
            # Validation mode
            model.eval()
            val_loss = 0 # Record validation set loss
            
            with torch.no_grad():
                for batch, (x, y, z) in enumerate(val_dataloader):
                    x = x.to(device)
                    y = y.to(device)
                    z = z.to(device)

                    z_pred = model(x, src_tim, y, tgt_tim)
                    loss = criterion(z_pred.transpose(1, 2), z)

                    val_loss += loss.item()
                    
            val_loss /= len(val_dataloader) # Compute average validation set loss
            
            print({ 'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss })
            
            # Check for early stopping
            if val_loss < best_loss - min_delta: # If there's a significant improvement in validation loss
                best_loss = val_loss # Update the best loss
                best_model = model.state_dict() # Save the best model parameters
                patience = 20 # Reset patience
            else: # If there's no significant improvement in validation loss
                patience -= 1 # Decrease patience
                if patience == 0: # If patience runs out
                    print('Early stopping') 
                    break # Stop training
                    
        # Load the best model parameters
        model.load_state_dict(best_model)
        
        # Evaluate the final model performance on the test set
        # Not implemented...

        return model

    def predict(self, dataset, tim, model, args, next_words=169):
        """生成新序列"""
        # 设置设备
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        
        model.eval()

        dataloader = DataLoader(dataset, batch_size=args.batch_size, drop_last=True)
        
        new_words = []
        
        timeloader = DataLoader(tim, batch_size=args.batch_size)
        src_tim = next(iter(timeloader))[0]
        src_tim = src_tim.to(device)

        tgt_tim = next(iter(timeloader))[1]
        tgt_tim = tgt_tim.to(device)
        
        with torch.no_grad():
            for batch, (x, y, z) in tqdm(enumerate(dataloader)):
                x = x.to(device)
                src_word = x.cpu()
                src_time = src_tim.cpu()
                
                y = y.to(device)
                tgt_word = y.cpu()
                tgt_time = tgt_tim.cpu()
                
                for i in range(next_words):
                    y_pred = model(torch.tensor(src_word.to(device)), torch.tensor(src_time.to(device)), torch.tensor(tgt_word[:, i:].to(device)), torch.tensor(tgt_time[:, i:].to(device)))
                    
                    col = np.array([], dtype=int)
                    tim = np.array([], dtype=int)
                    
                    for row in range(len(y_pred)):
                        last_word_logits = y_pred[row][-1]

                        p = torch.nn.functional.softmax(last_word_logits, dim=0).cpu().detach().numpy()
                        word_index = np.random.choice(len(last_word_logits), p=p)
                        col = np.append(col, word_index)
                        tim = np.append(tim, i)
                    
                    if i == 0:
                        predict = col[:, np.newaxis]
                    else:
                        predict = np.concatenate((predict, col[:, np.newaxis]), axis=1)

                    tim = torch.tensor(tim[:, np.newaxis])
                    tgt_time = torch.cat((tgt_time, tim), dim=1)
                        
                    col = torch.tensor(col[:, np.newaxis])
                    tgt_word = torch.cat((tgt_word, col), dim=1)

                new_words.extend(predict.tolist())

        return np.array(new_words)[:, 1:].tolist()

    def generate(self, max_epochs=10, batch_size=32):
        # Iterate over clusters and train models
        generated_sequence = []
        random.shuffle(self.activity_set)
        activity_sequences = [seq[1:] for seq in self.activity_set]
        ravel = np.ravel(np.array(activity_sequences))
        vocab = set(np.unique(ravel))
        n_vocab = len(vocab)

        parser = argparse.ArgumentParser()
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        parser.add_argument('--device', type=str, default=device)
        parser.add_argument('--max-epochs', type=int, default=max_epochs)
        parser.add_argument('--batch-size', type=int, default=batch_size)
        parser.add_argument('--sequence-length', type=int, default=167)
        args = parser.parse_args(args=[])


        tim = [[i for i in range(168)]for item in range(args.batch_size)]
        tim  = Timeset(tim)
        
        dataset = Dataset(self.activity_set)

        model = Model(self.activity_set, n_vocab, device).to(device) 

        self.train(dataset, tim, model, args)
        words = self.predict(dataset, tim, model, args)

        dicts = dataset.index_to_word

        predit_sequence = []

        tmp_result = []

        predit_sequence.extend([[dicts[item] for item in seq] for seq in tqdm(words)])

        # 遍历预测结果，为每条结果添加对应的ID
        for idx, pred_seq in enumerate(predit_sequence):
            # 使用dataset.get_sequence_id(idx)获取当前序列对应的ID
            sequence_id = dataset.get_sequence_id(idx)
            # 创建新的序列，ID作为第一列
            result_with_id = [sequence_id] + pred_seq
            tmp_result.append(result_with_id)
        generated_sequence.append(tmp_result)

        return generated_sequence