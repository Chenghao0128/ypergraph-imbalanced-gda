import os
"""
encoder and elr module for PALA
"""
import torch
from torch import nn
from GNN.ppmi_conv import PPMIConv
import torch.nn.functional as F

class add_compensation(nn.Module):
    def __init__(self, nodes_num, encoder_dim, device):
        super(add_compensation, self).__init__()
        self.compensation = nn.Parameter(torch.FloatTensor(nodes_num, encoder_dim).normal_(-1,1).to(device))
        self.compensation.requires_grad_(True)

    def forward(self, input):
        return input + self.compensation


class GNN(nn.Module):
    def __init__(self, source_data, encoder_dim, drop_out, feature_num, device, **kwargs):
        super(GNN, self).__init__()
        weights = [None, None]
        biases = [None, None]

        self.dropout_layers = [nn.Dropout(drop_out) for _ in weights]

        self.compensation_layers = nn.ModuleList(
            [add_compensation(source_data.size(0), encoder_dim, device),
             add_compensation(source_data.size(0), encoder_dim, device),]
        )

        self.conv_layers = nn.ModuleList([
            PPMIConv(feature_num, encoder_dim, weight=weights[0], bias = biases[0], **kwargs),
            PPMIConv(encoder_dim, encoder_dim, weight=weights[1], bias = biases[1], **kwargs),
        ]).to(device)

    def forward(self, x, edge_index, cache_name, compensate, device, use_ppmi = True):
        x = x.to(device)
        edge_index = edge_index.to(device)
        for i, conv_layer in enumerate(self.conv_layers):
            x = conv_layer(x, edge_index, use_ppmi = use_ppmi, cache_name= cache_name)
            if compensate:
                x = self.compensation_layers[i](x)
            if i < len(self.conv_layers) - 1:
                x = F.relu(x)
                x = self.dropout_layers[i](x)
        return x


class GNNEncoder(nn.Module):
    def __init__(self,source_data, encoder_dim,drop_out,feature_num,device,**kwargs):
        super(GNNEncoder,self).__init__()

        self.GCNConv = GNN(source_data,encoder_dim,drop_out,feature_num,device,**kwargs)
        self.num_prototypes = source_data.y.max().item()+1
        self.prototypes = nn.Parameter(torch.randn(self.num_prototypes,encoder_dim))
        self.classifier = nn.Linear(encoder_dim,self.num_prototypes)


    def forward(self, x, edge_index, cache_name, compensate,device,use_ppmi=True):
        embedding = self.GCNConv(x, edge_index, cache_name, compensate,device,use_ppmi=use_ppmi)
        logits = self.classifier(embedding)

        return embedding,logits


class elr_loss_module(nn.Module):
    def __init__(self,target_data,device,beta = 0.9,temperature=0.5):
        super(elr_loss_module,self).__init__()

        num_nodes= target_data.x.size(0)
        num_class = int(os.environ['E18_NUM_CLASSES'])
        self.memory_bank = torch.zeros((num_nodes,num_class)).to(device)
        self.beta = beta
        self.temperature = temperature

    def forward(self,target_feature,prototypes):

        target_feature_nor = F.normalize(target_feature,dim=1)
        prototypes_nor = F.normalize(prototypes,dim=1)

        similarity = torch.einsum('nd,md->nm',target_feature_nor,prototypes_nor) / self.temperature
        coefficient = F.softmax(similarity,dim=1)

        # update memory bank
        with torch.no_grad():
            self.memory_bank = self.beta * self.memory_bank + (1 - self.beta) * coefficient

        elr_loss = -torch.mean(torch.log(1-torch.sum(self.memory_bank * coefficient,dim=1)))

        return elr_loss