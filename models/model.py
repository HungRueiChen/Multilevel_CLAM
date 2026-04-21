import torch

import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pdb
import os
import json

"""
Attention Network without Gating (2 fc layers)
args:
    L: input feature dimension
    D: hidden layer dimension
    dropout: whether to use dropout (p = 0.25)
    n_classes: number of classes 
"""
class Attn_Net(nn.Module):

    def __init__(self, L = 1024, D = 256, dropout = False, n_classes = 1):
        super(Attn_Net, self).__init__()
        self.module = [
            nn.Linear(L, D),
            nn.Tanh()]

        if dropout:
            self.module.append(nn.Dropout(0.25))

        self.module.append(nn.Linear(D, n_classes))
        
        self.module = nn.Sequential(*self.module)
    
    def forward(self, x):
        return self.module(x), x # N x n_classes

"""
Attention Network with Sigmoid Gating (3 fc layers)
args:
    L: input feature dimension
    D: hidden layer dimension
    dropout: whether to use dropout (p = 0.25)
    n_classes: number of classes 
"""
class Attn_Net_Gated(nn.Module):
    def __init__(self, L = 1024, D = 256, dropout = False, n_classes = 1):
        super(Attn_Net_Gated, self).__init__()
        self.attention_a = [
            nn.Linear(L, D),
            nn.Tanh()]
        
        self.attention_b = [nn.Linear(L, D),
                            nn.Sigmoid()]
        if dropout:
            self.attention_a.append(nn.Dropout(0.25))
            self.attention_b.append(nn.Dropout(0.25))

        self.attention_a = nn.Sequential(*self.attention_a)
        self.attention_b = nn.Sequential(*self.attention_b)
        
        self.attention_c = nn.Linear(D, n_classes)

    def forward(self, x):
        a = self.attention_a(x)
        b = self.attention_b(x)
        A = a.mul(b)
        A = self.attention_c(A)
        return A, x

"""
args:
    gate: whether to use gated attention network
    size_arg: config for network size
    dropout: whether to use dropout
    k_sample: number of positive/neg patches to sample for instance-level training
    dropout: whether to use dropout (p = 0.25)
    n_classes: number of classes 
    instance_loss_fn: loss function to supervise instance-level training
    subtyping: whether it's a subtyping problem
"""
class CLAM_SB(nn.Module):
    def __init__(self, gate = True, size_arg = "small", dropout = 0., n_classes=1,
         embed_dim=1024):
        super().__init__()
        self.size_dict = {"small": [embed_dim, 512, 256], "big": [embed_dim, 512, 384]}
        size = self.size_dict[size_arg]
        fc = [nn.Linear(size[0], size[1]), nn.ReLU(), nn.Dropout(dropout)]
        if gate:
            attention_net = Attn_Net_Gated(L = size[1], D = size[2], dropout = dropout, n_classes = 1)
        else:
            attention_net = Attn_Net(L = size[1], D = size[2], dropout = dropout, n_classes = 1)
        fc.append(attention_net)
        self.attention_net = nn.Sequential(*fc)

    def forward(self, h, label=None, instance_eval=False, return_features=False, attention_only=False):
        A, h = self.attention_net(h)  # NxK
        A = torch.transpose(A, 1, 0)  # KxN
        if attention_only:
            return A
        A_raw = A
        A = F.softmax(A, dim=1)  # softmax over N
        M = torch.mm(A, h)
        
        return A_raw, M


class CLAM_MultiLevel(nn.Module):
    def __init__(self, embed_dim=1024, n_classes=3, dropout=0.25, gate = True, size_arg = "small", deeper_head=False):
        """
        Args:
            embed_dim: The dimension of each CLAM_SB output.
            n_classes: Number of output classes.
            dropout: Dropout probability for final classifier.
            deeper_head: If True, use a two-layer FC head (1536→256→n_classes) instead of linear.
        """
        super().__init__()

        self.clam1 = CLAM_SB(n_classes = n_classes, embed_dim = embed_dim, dropout = dropout, gate = gate, size_arg = size_arg)
        self.clam2 = CLAM_SB(n_classes = n_classes, embed_dim = embed_dim, dropout = dropout, gate = gate, size_arg = size_arg)
        self.clam3 = CLAM_SB(n_classes = n_classes, embed_dim = embed_dim, dropout = dropout, gate = gate, size_arg = size_arg)

        self.concat_dim = 3 * 512  # Since we concatenate three vectors

        # Fully connected classifier after concatenation
        if deeper_head:
            self.fc = nn.Sequential(
                nn.Linear(self.concat_dim, 256),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(256, n_classes)
            )
        else:
            self.fc = nn.Sequential(
                nn.Linear(self.concat_dim, n_classes)
            )
    
    def forward(self, h1, h2, h3, attention_only=False):
        """
        Args:
            h1, h2, h3: Feature tensors from three different input levels.
            attention_only: Whether to return attention weights only.
        Returns:
            If attention_only: A tuple (A1, A2, A3) containing attention matrices.
            Otherwise: The final classification output.
        """
        A1, M1 = self.clam1(h1, attention_only=attention_only)
        A2, M2 = self.clam2(h2, attention_only=attention_only)
        A3, M3 = self.clam3(h3, attention_only=attention_only)
        
        if attention_only:
            return A1, A2, A3  # Return attention matrices
        
        # Concatenate the three feature vectors
        M_concat = torch.cat((M1, M2, M3), dim=1)
        
        # Classification
        output = self.fc(M_concat)
        Y_hat = torch.topk(output, 1, dim = 1)[1]
        Y_prob = F.softmax(output, dim = 1)
        
        return output, Y_prob, Y_hat, A1, A2, A3
