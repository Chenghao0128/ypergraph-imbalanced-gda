from torch_geometric.data import InMemoryDataset, Data
from torch_geometric.io import read_txt_array
import torch
import os.path as osp
import numpy as np
from torch_scatter import scatter_add
import torch_geometric
import torch.nn.functional as F
import random

class LoadDataset(InMemoryDataset):
    """
    data loader for graph data
    """
    def __init__(self,root,name,transform=None,pre_transform=None,pre_filter=None):
        super().__init__(root,transform,pre_transform,pre_filter)
        self.name=name
        self.root=root

        self.data, self.slices = torch.load(self.processed_paths[0])

    @property
    def raw_file_names(self):
        return ["docs.txt","edgelist.txt","labels.txt"]

    @property
    def processed_file_names(self):
        return ["data.pt"]

    def download(self):
        pass

    def process(self):
        edge_path = osp.join(self.raw_dir,'{}.edgelist.txt'.format(self.name))
        edge_index = read_txt_array(edge_path, sep=',', dtype = torch.long).t()

        docs_path = osp.join(self.raw_dir, '{}.docs.txt'.format(self.name))
        f = open(docs_path, 'rb')
        content_list = []
        for line in f.readlines():
            line = str(line, encoding = 'UTF-8')
            content_list.append(line)
        x = np.array(content_list, dtype = int)
        x = torch.from_numpy(x).to(torch.float)

        label_path = osp.join(self.raw_dir,'{}.labels.txt'.format(self.name))
        f = open(label_path,'rb')
        content_list = []
        for line in f.readlines():
            line = str(line, encoding = 'UTF-8')
            line = line.replace("\r","").replace("\n","")
            content_list.append(line)
        y = np.array(content_list,dtype = int)
        y = torch.from_numpy(y).to(torch.int64)

        data_list = []
        data = Data(x = x, edge_index = edge_index,y = y )
        random_node_indices = np.random.permutation(y.shape[0])
        training_size = int(len(random_node_indices) * 0.8)
        val_size = int(len(random_node_indices) * 0.1)
        train_node_indices = random_node_indices[:training_size]
        val_node_indices = random_node_indices[training_size:training_size+val_size]
        test_node_indices = random_node_indices[training_size+val_size:]

        train_masks = torch.zeros([y.shape[0]], dtype = torch.bool)
        train_masks[train_node_indices] = 1
        val_masks = torch.zeros([y.shape[0]], dtype = torch.bool)
        val_masks[val_node_indices] = 1
        test_masks = torch.zeros([y.shape[0]], dtype = torch.bool)
        test_masks[test_node_indices] = 1

        data.train_mask = train_masks
        data.val_mask = val_masks
        data.test_mask = test_masks

        if self.pre_transform is not None:
            data = self.pre_transform(data)

        data_list.append(data)

        data, slices = self.collate([data])

        torch.save((data, slices), self.processed_paths[0])


def make_longtailed_data_remove(edge_index, label, n_data, n_cls, ratio, train_mask):
    """
    make long-tailed data by removing nodes sequentially
    method comes form paper 'GraphENS: Neighbor-Aware Ego Network Synthesis for Class-Imbalanced Node Classification'
    code:https://github.com/JoonHyung-Park/GraphENS
    """
    # sort from major to minor
    n_data = torch.tensor(n_data)
    sorted_n_data, indices = torch.sort(n_data, descending=True)
    inv_indices = np.zeros(n_cls, dtype=np.int64)
    for i in range(n_cls):
        inv_indices[indices[i].item()] = i
    assert (torch.arange(len(n_data))[indices][torch.tensor(inv_indices)] - torch.arange(len(n_data))).sum().abs() < 1e-12

    #compute number of nodes for each class following LT rules
    mu = np.power(1/ratio, 1/(n_cls - 1))
    n_round = []
    class_num_list = []
    for i in range(n_cls):
        assert int(sorted_n_data[0].item() * np.power(mu,i)) >= 1
        class_num_list.append(int(min(sorted_n_data[0].item() * np.power(mu,i), sorted_n_data[i])))
        """
        remove low degree nodes sequentially(10 steps)
        since degrees of remaining nodes are changed when some nodes are moved
        """
        #we do not remove the nodes of magjor
        if i <1 :
            n_round.append(1)
        else:
            n_round.append(10)
    class_num_list = np.array(class_num_list)
    class_num_list = class_num_list[inv_indices]
    n_round = np.array(n_round)[inv_indices]

    #compute the removing nodes for each class
    remove_class_num_list = [n_data[i].item() - class_num_list[i] for i in range(n_cls)]
    remove_idx_list = [[] for _ in range(n_cls)]
    cls_idx_list = []
    index_list = torch.arange(len(train_mask))
    original_mask = train_mask.clone()

    device = label.device
    index_list = index_list.to(device)

    for i in range(n_cls):
        cls_idx_list.append(index_list[(label == i) & original_mask])
    # compute remove nodes index
    for i in indices.numpy():
        for r in range(1,n_round[i]+1):
            # find already removed nodes
            node_mask = label.new_ones(label.size(), dtype = torch.bool)
            node_mask[sum(remove_idx_list, [])] = False

            # remove connection with removed nodes in edge
            row, col = edge_index[0], edge_index[1]
            row_mask = node_mask[row]
            col_mask = node_mask[col]
            edge_mask = row_mask & col_mask

            # compute degree
            degree = scatter_add(torch.ones_like(col[edge_mask]), col[edge_mask], dim_size = label.size(0)).to(row.device)
            degree = degree[cls_idx_list[i]]

            # remove low degree nodes first
            _, remove_idx = torch.topk(degree, (r * remove_class_num_list[i])//n_round[i], largest = False)
            remove_idx = cls_idx_list[i][remove_idx]
            remove_idx_list[i] = list(remove_idx.cpu().numpy())

    # find removed nodes
    node_mask = label.new_ones(label.size(), dtype = torch.bool)
    node_mask[sum(remove_idx_list, [])] = False

    # remove connection with removed nodes in edge
    row, col = edge_index[0], edge_index[1]
    row_mask = node_mask[row]
    col_mask = node_mask[col]
    edge_mask = row_mask & col_mask

    train_mask = node_mask & train_mask
    idx_info = []
    for i in range(n_cls):
        cls_indices = index_list[(label == i) & train_mask]
        idx_info.append(cls_indices)

    return list(class_num_list), train_mask, idx_info, node_mask, edge_mask


def sampling_anchor_nodes(data, k, use_ppmi = True):
    """
    sampling anchor nodes for each class according to degrees
    """
    labels = data.y
    anchor_nodes = []
    label_class = torch.unique(labels)

    # sampling by using ppmi matrix
    if use_ppmi:
        for label in label_class:
            class_nodes = (labels == label).nonzero().squeeze()
            degrees = torch_geometric.utils.degree(data.global_adj[0], num_nodes = data.num_nodes)
            _, sorted_indices = torch.sort(degrees[class_nodes], descending=True)
            anchor_nodes.extend(class_nodes[sorted_indices[:k]].tolist())

    # sampling by using adjacent matrix
    else:
        for label in label_class:
            class_nodes = (labels == label).nonzero().squeeze()
            degrees = torch_geometric.utils.degree(data.edge_index[0], num_nodes = data.num_nodes)
            _, sorted_indices = torch.sort(degrees[class_nodes], descending=True)
            anchor_nodes.extend(class_nodes[sorted_indices[:k]].tolist())

    return anchor_nodes


def get_new_cl_samples(distance,gamma,encoded_q,prototype,epsilon,positive=True):
    """
    get contrastive learning samples for each node
    """
    n = distance.shape[0]
    m,k=encoded_q.size()
    new_cl_samples = torch.zeros(n,gamma*2,k).to(encoded_q.device)
    z = encoded_q.size(0) - 1
    epsilon1=random.uniform(0,epsilon)

    # get positive samples
    if positive:
        for i in range(n):
            if (z+1) >= gamma*2:
                new_cl_samples[i][:gamma*2] =  (1-epsilon1) * encoded_q[:gamma*2] + epsilon1 * prototype.unsqueeze(0)
            else:
                new_cl_samples[i][:z] =  (1-epsilon1) * encoded_q[:z] + epsilon1 * prototype.unsqueeze(0)
                m=gamma*2-(z+1)
                n=z
                while m > 0:
                    index = min(z,m)
                    new_cl_samples[i][n:n+index] = (1-epsilon1) * encoded_q[:index] + epsilon1 * prototype.unsqueeze(0)
                    n = n+index
                    m = m-index

    # get negative samples
    else:
        for i in range(n):
            _,sorted_indices = torch.topk(distance[i],gamma*2)
            new_cl_samples[i][:gamma] = encoded_q[sorted_indices[:gamma]]
            remain_indices = sorted_indices[gamma:]
            new_cl_samples[i][gamma:] =  (1-epsilon1) * encoded_q[remain_indices] + epsilon1 * prototype.unsqueeze(0)

    return new_cl_samples

def prototype_contrastive_loss(encoded_f,encoded_g,anchor_nodes,query_nodes,prototypes,epsilon,labels,gamma):
    """
    prototype-anchored learning
    """
    num_class = labels.max().item() + 1

    encoded_f_nor = F.normalize(encoded_f,dim=1)
    encoded_g_nor = F.normalize(encoded_g,dim=1)
    prototypes_nor = F.normalize(prototypes,dim=1)


    # update prototypes(prototype recalibration)
    class_masks = torch.stack([(labels == label) for label in range(num_class)])
    weights = 1 / (1 + torch.exp(-torch.einsum('cd,nd->cn', prototypes_nor, encoded_f_nor)))
    weights = torch.einsum('cn,cn->c', class_masks.float(), weights) / class_masks.sum(dim=1)
    new_prototypes = torch.log(weights).unsqueeze(1) + prototypes
    new_prototypes_nor = F.normalize(new_prototypes, dim=1)

    p_loss = 0.0
    for label in range(num_class):
        class_nodes = [node for node in anchor_nodes if labels[node] == label]
        pos_nodes_q = [node for node in query_nodes if labels[node] == label]
        neg_nodes_q = [node for node in query_nodes if labels[node] != label]

        encoded_cl_g = encoded_g_nor[class_nodes]
        encoded_cl_f = encoded_f_nor[class_nodes]

        neg_prototype = new_prototypes[torch.arange(new_prototypes.size(0)) != label]
        neg_prototype_mean = neg_prototype.mean(dim=0)

        neg_l2_norm = torch.matmul((torch.norm(encoded_cl_g, p=2, dim=1,keepdim = True)), (torch.norm(encoded_f_nor[neg_nodes_q],p=2,dim=1,keepdim=True)).T)
        neg_distance = 1-torch.matmul(encoded_cl_g,encoded_f_nor[neg_nodes_q].T) / neg_l2_norm
        pos_distance = neg_distance.clone()

        # get negative/positive CL samples
        new_pos_samples = get_new_cl_samples(pos_distance,gamma,encoded_f[pos_nodes_q],new_prototypes[label],epsilon,positive=True)
        new_neg_samples = get_new_cl_samples(neg_distance,gamma,encoded_f[neg_nodes_q],neg_prototype_mean,epsilon,positive=False)

        new_pos_samples_nor = F.normalize(new_pos_samples,dim=1)
        new_neg_samples_nor = F.normalize(new_neg_samples,dim=1)

        # calculate prototype-anchored learning loss
        # Log-domain evaluation of the exact released scalar reductions.
        l1 = torch.logsumexp(torch.einsum('nd,nmd->nm',encoded_cl_g,new_neg_samples_nor).reshape(-1),dim=0)
        l2 = torch.logsumexp(torch.einsum('nd,md->nm',encoded_cl_f,neg_prototype).reshape(-1),dim=0)
        l3 = torch.logsumexp((-torch.einsum('nd,nmd->nm',encoded_cl_g,new_pos_samples_nor)).reshape(-1),dim=0)
        l4 = torch.logsumexp((-torch.einsum('nd,md->nm',encoded_cl_g,prototypes[label].unsqueeze(1))).reshape(-1),dim=0)
        loss = F.softplus(torch.logaddexp(l1,l2)+torch.logaddexp(l3,l4))
        print('PROTOTYPE_SCALARS',label,{k:float(v.detach()) for k,v in [('l1',l1),('l2',l2),('l3',l3),('l4',l4),('loss',loss)]},'prototype_finite',bool(torch.isfinite(prototypes).all()),'new_prototype_finite',bool(torch.isfinite(new_prototypes).all()),flush=True)
        p_loss += loss
    return p_loss / num_class


def compute_cluster_centers(logits, features):
    """
    calculate cluster centers in a non-parametric way
    """
    n, num_classes = logits.shape
    _, d = features.shape

    cluster_centers = torch.zeros((num_classes, d), device=logits.device)

    # calculate centers for each class
    for i in range(num_classes):

        class_probs = logits[:, i]

        weighted_features =  features * class_probs.unsqueeze(1)
        weighted_sum = weighted_features.sum(dim=0)

        total_prob_sum = class_probs.sum()

        cluster_centers[i] = weighted_sum / (total_prob_sum + 1e-8)

    return cluster_centers


def align_loss(encoded_target,prototypes, logits_t,labels,temperature=0.5):
    """
    contrastive alignment loss
    """
    num_class = labels.max().item() + 1
    centers = compute_cluster_centers(logits_t, encoded_target)

    centers_nor = F.normalize(centers,dim=1)
    encoded_target_nor = F.normalize(encoded_target,dim=1)
    prototypes_nor = F.normalize(prototypes,dim=1)

    # calculate pseudo label
    similarity = torch.matmul(encoded_target_nor,centers_nor.T)
    target_labels = torch.argmax(similarity,dim=1)

    align_loss = 0.0
    for label in range(num_class):
        target_class_nodes =(target_labels == label).nonzero().squeeze(1)
        encoded_target_class = encoded_target_nor[target_class_nodes]

        # compute prototype-related weight
        class_similarity = torch.exp(torch.matmul(centers_nor[label],encoded_target_class.T) / temperature)
        class_similarity_sum = class_similarity.sum()
        weight = class_similarity / class_similarity_sum

        class_pos_similarity = torch.exp(torch.matmul(prototypes_nor[label],encoded_target_class.T) / temperature)
        class_all_similarity = torch.exp(torch.matmul(prototypes_nor,encoded_target_class.T) / temperature)
        class_all_similarity_sum = class_all_similarity.sum(dim=0)
        similarities = torch.log(class_pos_similarity / class_all_similarity_sum)
        align_loss += -torch.matmul(weight,similarities.unsqueeze(1))

    return align_loss / num_class
