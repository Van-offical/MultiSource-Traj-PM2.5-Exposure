"""
优化后的序列生成器
解决原代码中的类名冲突和结构问题
"""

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
from torch.utils.data import Dataset as TorchDataset, DataLoader
from torch.nn import Transformer
import torch.optim as optim
from logger import generator_logger
from config import ConfigManager


# Define a class for time-based dataset
class TimeDataset():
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


# Define a class for the main dataset - renamed to avoid conflict
class ActivityDataset(TorchDataset):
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
    def __init__(self, dataset, n_vocab, config_manager: ConfigManager = None):
        if config_manager is None:
            config_manager = ConfigManager()
        config = config_manager.generator
        
        super(Model, self).__init__(
            d_model=config.d_model,
            nhead=config.nhead,
            num_encoder_layers=config.num_encoder_layers,
            num_decoder_layers=config.num_decoder_layers,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            batch_first=True
        )
        self.loc_dim = config.d_model // 2
        self.tim_dim = config.d_model // 2
        
        # Initialize embedding matrices
        self.emb_loc = nn.Embedding(num_embeddings=n_vocab, embedding_dim=self.loc_dim)
        self.emb_tim = nn.Embedding(num_embeddings=168, embedding_dim=self.tim_dim)
        
        # Define positional encoding
        self.positional_encoding = PositionalEncoding(d_model=config.d_model, dropout=config.dropout)
        
        self.fc = nn.Linear(config.d_model, n_vocab) # Fully connected layer
    
    def forward(self, src_loc, src_tim, tgt_loc, tgt_tim, src_mask=None, tgt_mask=None):
        # 设置设备
        device = src_loc.device  # 从输入张量获取设备
        
        # Ensure time sequences match the length of location sequences
        # For source sequence (encoder input)
        if src_tim.size(1) != src_loc.size(1):
            if src_tim.size(1) > src_loc.size(1):
                src_tim = src_tim[:, :src_loc.size(1)]
            else:
                # Pad src_tim to match src_loc length
                pad_len = src_loc.size(1) - src_tim.size(1)
                if pad_len > 0:
                    src_tim = torch.cat([src_tim, src_tim[:, -pad_len:]], dim=1)
                else:
                    src_tim = src_tim[:, :src_loc.size(1)]
        
        # For target sequence (decoder input)
        if tgt_tim.size(1) != tgt_loc.size(1):
            if tgt_tim.size(1) > tgt_loc.size(1):
                tgt_tim = tgt_tim[:, :tgt_loc.size(1)]
            else:
                # Pad tgt_tim to match tgt_loc length
                pad_len = tgt_loc.size(1) - tgt_tim.size(1)
                if pad_len > 0:
                    tgt_tim = torch.cat([tgt_tim, tgt_tim[:, -pad_len:]], dim=1)
                else:
                    tgt_tim = tgt_tim[:, :tgt_loc.size(1)]
        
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
    def __init__(self, activity_set, n_vocab, config_manager: ConfigManager = None):
        self.activity_set = activity_set
        self.n_vocab = n_vocab
        self.config_manager = config_manager or ConfigManager()
        self.config = self.config_manager.generator
        self.device = torch.device(self.config.device if torch.cuda.is_available() else "cpu")
        
    def train(self, dataset, tim, model, config_manager: ConfigManager = None):
        """训练模型"""
        if config_manager is not None:
            self.config_manager = config_manager
            self.config = config_manager.generator
        
        device = self.device
        
        model.train()

        # Split the dataset into training and validation sets
        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

        # Create data loaders
        train_dataloader = DataLoader(train_dataset, batch_size=self.config.batch_size, drop_last=True)
        val_dataloader = DataLoader(val_dataset, batch_size=self.config.batch_size, drop_last=True)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.0001)
        
        timeloader = DataLoader(tim, batch_size=self.config.batch_size)
        src_tim = next(iter(timeloader))[0]
        src_tim = src_tim.to(device)

        tgt_tim = next(iter(timeloader))[1]
        tgt_tim = tgt_tim.to(device)
        
        # Early stopping parameters
        patience = 20 # Number of allowed epochs without improvement on validation set
        min_delta = 1e-6 # Minimum threshold for improvement
        best_loss = float('inf') # Record the best validation loss
        best_model = None # Record the best model parameters
        
        for epoch in range(self.config.max_epochs):
            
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
            
            generator_logger.info(f"Epoch {epoch}: Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            
            # Check for early stopping
            if val_loss < best_loss - min_delta: # If there's a significant improvement in validation loss
                best_loss = val_loss # Update the best loss
                best_model = model.state_dict() # Save the best model parameters
                patience = 20 # Reset patience
            else: # If there's no significant improvement in validation loss
                patience -= 1 # Decrease patience
                if patience == 0: # If patience runs out
                    generator_logger.info('Early stopping') 
                    break # Stop training
                    
        # Load the best model parameters
        model.load_state_dict(best_model)
        
        return model

    def predict(self, dataset, tim, model, next_words=10):
        """生成新序列"""
        device = self.device
        
        model.eval()

        dataloader = DataLoader(dataset, batch_size=self.config.batch_size, drop_last=True)
        
        new_words = []
        
        timeloader = DataLoader(tim, batch_size=self.config.batch_size)
        src_tim = next(iter(timeloader))[0]
        src_tim = src_tim.to(device)

        tgt_tim = next(iter(timeloader))[1]
        tgt_tim = tgt_tim.to(device)
        
        with torch.no_grad():
            for batch, (x, y, z) in tqdm(enumerate(dataloader), desc="Predicting"):
                x = x.to(device)
                src_word = x.cpu()
                src_time = src_tim.cpu()
                
                y = y.to(device)
                tgt_word = y.cpu()
                tgt_time = tgt_tim.cpu()
                
                for i in range(next_words):
                    y_pred = model(torch.tensor(src_word.to(device)), 
                                  torch.tensor(src_time.to(device)), 
                                  torch.tensor(tgt_word[:, i:].to(device)), 
                                  torch.tensor(tgt_time[:, i:].to(device)))
                    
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

    def generate(self, config_manager: ConfigManager = None):
        """生成新序列的主要接口"""
        if config_manager is not None:
            self.config_manager = config_manager
            self.config = config_manager.generator
            self.device = torch.device(self.config.device if torch.cuda.is_available() else "cpu")
        
        # Shuffle the activity set
        shuffled_activity_set = self.activity_set.copy()
        random.shuffle(shuffled_activity_set)
        
        # Extract activity sequences (skip the first column which is user ID)
        activity_sequences = [seq[1:] for seq in shuffled_activity_set]
        ravel = np.ravel(np.array(activity_sequences))
        vocab = set(np.unique(ravel))
        n_vocab = len(vocab)

        # Create time dataset
        tim_data = [[i for i in range(168)] for item in range(self.config.batch_size)]
        tim_dataset = TimeDataset(tim_data)
        
        # Create activity dataset
        dataset = ActivityDataset(shuffled_activity_set)

        # Initialize model
        model = Model(shuffled_activity_set, n_vocab, self.config_manager).to(self.device)

        # Train the model
        trained_model = self.train(dataset, tim_dataset, model, self.config_manager)
        
        # Generate predictions
        predicted_words = self.predict(dataset, tim_dataset, trained_model)

        # Map indices back to actual activity labels
        dicts = dataset.index_to_word
        predit_sequence = []

        tmp_result = []

        # Convert indices back to activity labels
        predit_sequence.extend([[dicts[item] for item in seq] for seq in tqdm(predicted_words, desc="Converting indices to labels")])

        # Add corresponding IDs to each generated sequence
        for idx, pred_seq in enumerate(predit_sequence):
            # Get the sequence ID from the original dataset
            sequence_id = dataset.get_sequence_id(idx % len(dataset.get_sequence_ids()))
            # Create new sequence with ID as first element
            result_with_id = [sequence_id] + pred_seq
            tmp_result.append(result_with_id)
        
        return [tmp_result]