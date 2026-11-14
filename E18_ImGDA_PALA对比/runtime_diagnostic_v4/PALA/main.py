import os,json,hashlib
from args import getargs
import os.path as osp
from utils import *
from torch_geometric.data import Data
import pickle
from sklearn.metrics import f1_score
from Models import *
import random
import numpy as np
import torch
import itertools

def encode(x, edge_index, cache_name, encoder, use_ppmi = True, compensate = False, mask = None):
    x = x.to(args.device)
    edge_index = edge_index.to(args.device)
    encoded_output, logits= encoder(x, edge_index, cache_name,compensate, args.device, use_ppmi = use_ppmi)
    if mask is not None:
        encoded_output = encoded_output[mask]
    return encoded_output, logits


def predict(data, cache_name, encoder):
    encoded_output, logits = encode(data.x, data.edge_index, cache_name, encoder)
    return logits


def evaluate(preds, labels):
    f1_micro = f1_score(labels.cpu().detach(), preds.cpu().detach(), average='micro')
    f1_macro = f1_score(labels.cpu().detach(), preds.cpu().detach(), average='macro')
    return f1_micro, f1_macro


def test(data, cache_name, models, mask = None):
    for model in models:
        model.eval()
    encoder = models[0]
    logits = predict(data, cache_name, encoder)
    np.save(os.environ['E18_OUTPUT']+'_last_logits.npy',logits.detach().cpu().numpy())
    preds = logits.argmax(dim=1)
    labels = data.y if mask is None else data.y[mask]
    f1_micro, f1_macro = evaluate(preds, labels)
    return f1_micro, f1_macro


def update_sample_queue(data, cache_name, models,last_sample_queue):
    """
    update sample queue each epoch
    """
    for model in models:
        model.eval()
    encoder = models[0]
    logits = predict(data, cache_name,encoder)
    np.save(os.environ['E18_OUTPUT']+'_last_logits.npy',logits.detach().cpu().numpy())
    preds = logits.argmax(dim=1)
    labels = data.y

    # misclassified nodes
    sample_queue = (preds != labels).nonzero().squeeze(1)
    sample_queue = sample_queue.tolist()
    num_class=data.y.max().item()+1

    sample_num = args.gamma * 2
    for label in range(num_class):
        class_nodes = [node for node in sample_queue if labels[node].item() == label]
        if len(last_sample_queue) >= 0 :
            last_class_nodes = [node for node in last_sample_queue if labels[node] == label]
        if len(class_nodes) < sample_num:
            if len(last_class_nodes) >= sample_num:
                nodes = [node for node in last_class_nodes if node not in class_nodes]
            else:
                all_class_nodes = (labels == label).nonzero().squeeze(1)
                all_class_nodes = all_class_nodes.tolist()
                nodes = random.sample(all_class_nodes, sample_num)
            sample_queue.extend(nodes)

    return sample_queue


def train(epoch, models, optimizer, source_data_train, target_data_train, sample_queue, elr_loss_model):
    for model in models:
        model.train()
    encoder_f = models[0]
    encoder_g = models[1]

    encoded_source_f, logits_s = encode(source_data_train.x,source_data_train.edge_index,cache_name=imbalance_cache_name, encoder=encoder_f,use_ppmi=True,compensate = True)
    encoded_source_g, _= encode(source_data_train.x,source_data_train.edge_index,cache_name=imbalance_cache_name, encoder=encoder_g,use_ppmi=True,compensate = True)
    encoded_target_f, logits_t = encode(target_data_train.x,target_data_train.edge_index,args.target,encoder=encoder_f)

    labels = source_data_train.y
    anchor_nodes= sampling_anchor_nodes(source_data_train,args.anchor_num,use_ppmi=True)
    prototypes = encoder_f.prototypes

    # calculate prototype CL loss
    print('LOADED_PROTOTYPE_FUNCTION',prototype_contrastive_loss.__code__.co_filename,flush=True)
    p_loss = prototype_contrastive_loss(encoded_source_f, encoded_source_g,anchor_nodes, sample_queue,prototypes, args.epsilon, labels, args.gamma)

    # calculate contrastive alignment loss
    alig_loss = align_loss(encoded_target_f,prototypes,logits_t,labels)

    # calculate early regularization learning loss
    elr_loss = elr_loss_model(encoded_target_f,prototypes)

    lc_loss=loss_func(logits_s,labels)

    if epoch <= 50:
        loss = lc_loss + p_loss + alig_loss
    else:
        loss = lc_loss + p_loss + alig_loss + elr_loss


    optimizer.zero_grad()
    print('LOSS_COMPONENTS',{'prototype':float(p_loss.detach()),'alignment':float(alig_loss.detach()),'classification':float(lc_loss.detach()),'elr':float(elr_loss.detach()),'source_finite':bool(torch.isfinite(encoded_source_f).all()),'target_finite':bool(torch.isfinite(encoded_target_f).all())},flush=True)
    assert torch.isfinite(loss), 'nonfinite training loss'
    with open(os.environ['E18_OUTPUT']+'_loss.jsonl','a') as f: f.write(json.dumps({'loss':float(loss.detach())})+'\n')
    loss.backward()
    optimizer.step()


'''----------------------begin_training----------------------------------'''
args = getargs()
random.seed(0);np.random.seed(0);torch.manual_seed(0)
os.environ['E18_NUM_CLASSES']=str(int(os.environ.get('E18_NUM_CLASSES','5')))
print(args)

#prepare data
source_path = osp.join(osp.dirname(osp.realpath(__file__)),'./','data',args.source)
source_dataset = LoadDataset(source_path, args.source)

target_path = osp.join(osp.dirname(osp.realpath(__file__)),'./','data',args.target)
target_dataset = LoadDataset(target_path, args.target)
source_data = source_dataset[0].to(args.device)
target_data = target_dataset[0].to(args.device)
imbalance_cache_name = args.source + str(args.imbalance_factor)

#make long_tail data
train_mask = source_data.train_mask.clone()
label = source_data.y
n_cls = label.max().item() + 1
n_data = []
train_label = label[train_mask]
for i in range(n_cls):
    data_num = (train_label == i).sum()
    n_data.append(int(data_num.item()))

class_num_list, new_train_mask, idx_info, node_mask, edge_mask =\
    make_longtailed_data_remove(source_data.edge_index, label, n_data, n_cls, args.imbalance_factor, train_mask.clone())

x = source_data.x
y = source_data.y
edge_index = source_data.edge_index

x_train = x[new_train_mask]
y_train = y[new_train_mask]

# re-mapping edge_index
train_node_indices = torch.nonzero(new_train_mask).squeeze()
node_map = {original_idx.item(): new_idx for new_idx, original_idx in enumerate(train_node_indices)}
new_edge_index = edge_index[:, edge_mask]
new_edge_index[0] = torch.tensor([node_map.get(idx.item(), -1) for idx in new_edge_index[0]], device = edge_index.device)
new_edge_index[1] = torch.tensor([node_map.get(idx.item(), -1) for idx in new_edge_index[1]], device = edge_index.device)
valid_edge_mask = (new_edge_index[0] != -1) & (new_edge_index[1] != -1)
new_edge_index = new_edge_index[:, valid_edge_mask]

imbalance_source_data = Data(
    x = x_train,
    y = y_train,
    edge_index = new_edge_index,
).to(args.device)

with open('tmp/'+imbalance_cache_name+'.pkl', 'rb') as f:
    source_edge_index, norm= pickle.load(f)
with open('tmp/'+args.target+'.pkl', 'rb') as f:
    target_edge_index, norm = pickle.load(f)

imbalance_source_data.global_adj = source_edge_index.to(args.device)
target_data.global_adj = target_edge_index.to(args.device)
loss_func = nn.CrossEntropyLoss().to(args.device)
os.environ['E18_NUM_CLASSES']=str(int(y_train.max().item())+1)
source_idx=train_node_indices.cpu().numpy()
with open('tmp/'+imbalance_cache_name+'.pkl','rb') as f:sa,sn=pickle.load(f)
with open('tmp/'+args.target+'.pkl','rb') as f:ta,tn=pickle.load(f)
torch.save({'source_x':x_train.cpu(),'source_y':y_train.cpu(),'source_edges':new_edge_index.cpu(),'source_global_edges':sa.cpu(),'source_global_norm':sn.cpu(),'target_x':target_data.x.cpu(),'target_y':target_data.y.cpu(),'target_edges':target_data.edge_index.cpu(),'target_global_edges':ta.cpu(),'target_global_norm':tn.cpu()},os.environ['E18_OUTPUT']+'_graphs.pt')
np.savez_compressed(os.environ['E18_OUTPUT']+'_inputs.npz',source_indices=source_idx,source_y=y_train.cpu().numpy(),target_y=target_data.y.cpu().numpy())
audit={'source_counts':torch.bincount(y_train).tolist(),'source_indices_sha256':hashlib.sha256(source_idx.tobytes()).hexdigest(),'source_nodes':len(y_train),'target_nodes':len(target_data.y),'features':int(x_train.shape[1]),'cache_max_source':int(source_edge_index.max()),'cache_max_target':int(target_edge_index.max())}
assert int(source_edge_index.max())<len(y_train) and int(target_edge_index.max())<len(target_data.y),'cache nodes mismatch'
with open(os.environ['E18_OUTPUT']+'_audit.json','w') as f:json.dump(audit,f,indent=2)


print("number of nodes for each class:", class_num_list)
print("Load data done! Start experiment!")


def main():
    best_f1_micro_per_time=[]
    best_f1_macro_per_time=[]


    for time in range(args.times):
        print("begin experiment {}".format(time+1))
        # set seed
        random.seed(int(os.environ.get('E18_TRAIN_SEED',time)))
        np.random.seed(int(os.environ.get('E18_TRAIN_SEED',time)))
        torch.manual_seed(int(os.environ.get('E18_TRAIN_SEED',time)))
        torch.cuda.manual_seed(time)

        # set models
        encoder_f = GNNEncoder(imbalance_source_data, args.encoder_dim, args.drop_out, source_data.x.shape[1],
                      args.device).to(args.device)
        encoder_g = GNNEncoder(imbalance_source_data, args.encoder_dim, args.drop_out, source_data.x.shape[1],
                      args.device).to(args.device)
        elr_loss_model = elr_loss_module(target_data,args.device,args.beta)
        models = [encoder_f,encoder_g]
        params = itertools.chain(*[model.parameters() for model in models])
        optimizer = torch.optim.Adam(params, lr = args.learning_rate, weight_decay=args.weight_decay)

        # begin a training with 200 epochs
        best_f1_micro = 0.0
        best_f1_macro = 0.0
        last_sample_queue = []
        for epoch in range(args.epochs):
            sample_queue = update_sample_queue(imbalance_source_data, imbalance_cache_name, models, last_sample_queue)
            last_sample_queue = sample_queue
            train(epoch, models,optimizer,imbalance_source_data,target_data, last_sample_queue, elr_loss_model)
            f1_micro, f1_macro = test(target_data, args.target,models)
            if epoch % 10 == 0:
                print("time: {}, Epoch: {}, f1_micro: {:.4f}, f1_macro: {:.4f}".format(time+1, epoch,  f1_micro,f1_macro))
            if epoch == args.epochs - 1:
                best_f1_micro = f1_micro
                best_f1_macro = f1_macro
        print("============================================================")
        line = " experiment {} done, results: best_f1_micro: {:.4f}, best_f1_macro: {:.4f}" \
            .format( time+1, best_f1_micro, best_f1_macro)
        print(line)
        best_f1_micro_per_time.append(best_f1_micro)
        best_f1_macro_per_time.append(best_f1_macro)

    best_f1_micro_per_time_np=np.array(best_f1_micro_per_time)
    best_f1_macro_per_time_np=np.array(best_f1_macro_per_time)
    micro_avg_value = np.mean(best_f1_micro_per_time_np)
    micro_std_value = np.std(best_f1_micro_per_time_np)
    macro_avg_value = np.mean(best_f1_macro_per_time_np)
    macro_std_value = np.std(best_f1_macro_per_time_np)
    print("===============================================================================================\n")
    print("source:{}, target:{}, imbalanced factor: {}, experiment time: {},task done!".format(args.source,args.target,args.imbalance_factor,args.times))

    print("best f1_micro  results:")
    for value in best_f1_micro_per_time:
        print("{:.4f}".format(value))

    print("best macro  results:")
    for value in best_f1_macro_per_time:
        print("{:.4f}".format(value))

    print("micro average value:",micro_avg_value)
    print("micro std value:",micro_std_value)
    print("macro average value:",macro_avg_value)
    print("macro std value:",macro_std_value)


if __name__ == "__main__":
    main()
