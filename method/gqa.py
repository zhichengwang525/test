import torch 
import torch.nn as nn 
dropout_layer = nn.Dropout(p = 0.5)
t1 = torch.Tensor([1, 2, 3])
t2 = dropout_layer(t1)
print(t2)
