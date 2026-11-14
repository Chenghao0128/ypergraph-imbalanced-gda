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
    encoded_output = encoder(x, edge_index, cache_name,compensate, args.device, use_ppmi = use_ppmi)
    if mask is not None:
        encoded_output = encoded_output[mask]
    return encoded_output


def predict(data, cache_name, classifier_model, encoder, compensate, mask = None):
    encoded_output = encode(data.x, data.edge_index, cache_name, encoder)
    logits = classifier_model(encoded_output)
    return logits


def evaluate(preds, labels):
    f1_micro = f1_score(labels.cpu().detach(), preds.cpu().detach(), average='micro')
    f1_macro = f1_score(labels.cpu().detach(), preds.cpu().detach(), average='macro')
    return f1_micro, f1_macro


def test(data, cache_name, models,compensate = False, mask = None):
    for model in models:
        model.eval()
    encoder = models[0]
    classifier_model = models[1]
    logits = predict(data, cache_name, classifier_model, encoder,compensate, mask)
    np.save(os.environ['E18_OUTPUT']+'_last_logits.npy',logits.detach().cpu().numpy())
    preds = logits.argmax(dim=1)
    labels = data.y if mask is None else data.y[mask]
    f1_micro, f1_macro = evaluate(preds, labels)
    return f1_micro, f1_macro


def train(models, optimizer, source_data_train, target_data_train):
    for model in models:
        model.train()
    encoder = models[0]
    classifier_model = models[1]

    local_source_embedding = encode(source_data_train.x, source_data_train.edge_index, imbalance_cache_name, encoder, use_ppmi=False, compensate=True)
    local_target_embedding = encode(target_data_train.x, target_data_train.edge_index, args.target, encoder, use_ppmi=False)

    global_source_embedding = encode(source_data_train.x, source_data_train.edge_index, imbalance_cache_name, encoder, use_ppmi=True, compensate=True)
    global_target_embedding = encode(target_data_train.x, target_data_train.edge_index, args.target, encoder, use_ppmi=True)

    source_embedding = local_source_embedding + global_source_embedding
    target_embedding = local_target_embedding + global_target_embedding

    local_anchor_nodes = sampling_anchor_nodes(source_data_train, args.k, use_ppmi=False)
    global_anchor_nodes = sampling_anchor_nodes(source_data_train, args.k, use_ppmi=True)
    labels = source_data_train.y

    # calculate cross branch prototype CL
    _, counts = label.unique(return_counts=True)
    cb_cL_loss = cross_branch_prototype_contrastive_loss(local_anchor_nodes, global_anchor_nodes, local_source_embedding, global_source_embedding, labels, counts, args.dynamic_temperature)

    # calculate cross domain CL
    cd_cl_loss = cross_domain_contrastive_loss(local_anchor_nodes, global_anchor_nodes, local_source_embedding, global_source_embedding, target_embedding, labels)

    logits = classifier_model(global_source_embedding)
    lc_loss = loss_func(logits, labels)

    loss = cb_cL_loss + cd_cl_loss + lc_loss

    optimizer.zero_grad()
    assert torch.isfinite(loss), 'nonfinite training loss'
    with open(os.environ['E18_OUTPUT']+'_loss.jsonl','a') as f: f.write(json.dumps({'loss':float(loss.detach())})+'\n')
    loss.backward()
    if 'E21_DIAGNOSTIC' in os.environ:
        zz=global_source_embedding.detach();ww=classifier_model[0].weight.detach();expected=zz.numpy()@ww.numpy().T+classifier_model[0].bias.detach().numpy()
        report=dict(epoch=len(history)+1,loss=float(loss.detach()),source_ce=float(lc_loss.detach()),cross_branch=float(cb_cL_loss.detach()),cross_domain=float(cd_cl_loss.detach()),source_fit=float((logits.argmax(1)==labels).float().mean()),embedding_rms=float(zz.square().mean().sqrt()),classifier_matmul_error=float(np.max(np.abs(expected-logits.detach().numpy()))),grad_norms={str(i):float(p.grad.norm()) for i,p in enumerate(encoder.parameters()) if p.grad is not None})
        history.append(report);print(json.dumps(report),flush=True)
    optimizer.step()



from pathlib import Path
import sys,io
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
# CPU load portability; thread safety established separately.
torch.set_num_threads(1)
torch.storage._load_from_bytes=lambda b:torch.load(io.BytesIO(b),map_location='cpu',weights_only=False)
args=getargs()
args.device='cpu'
stem=ROOT.parent/'E18_ImGDA_PALA对比/initial_author_results_v3/ImGDA_ACMv9_to_Citationv1_if20_seed0'
g=torch.load(str(stem)+'_graphs.pt',map_location='cpu',weights_only=True)
source_data_train=Data(x=g['source_x'],y=g['source_y'],edge_index=g['source_edges'],global_adj=g['source_global_edges'])
target_data_train=Data(x=g['target_x'],y=g['target_y'],edge_index=g['target_edges'],global_adj=g['target_global_edges'])
imbalance_cache_name='source';args.target='target';label=source_data_train.y
# Read full-source counts exactly as public main.py (a known discrepancy vs sampled counts).
orig=torch.load(ROOT.parent/'E18_ImGDA_PALA对比/runtime_singlethread/ImGDA/data/ACMv9/processed/data.pt',map_location='cpu',weights_only=False)[0]
label=orig.y
random.seed(0);np.random.seed(0);torch.manual_seed(0)
encoder=GNNEncoder(source_data_train,args.encoder_dim,args.drop_out,source_data_train.x.shape[1],'cpu');clf=nn.Sequential(nn.Linear(args.encoder_dim,5))
for layer in encoder.conv_layers:
 layer.cache_dict['source']=(g['source_global_edges'],g['source_global_norm']);layer.cache_dict['target']=(g['target_global_edges'],g['target_global_norm'])
models=[encoder,clf];optimizer=torch.optim.Adam(itertools.chain(*[m.parameters() for m in models]),lr=args.learning_rate,weight_decay=args.weight_decay);loss_func=nn.CrossEntropyLoss();history=[]
# Actual first projection compared against independent numpy/float64 on selected rows.
a=source_data_train.x[:32];w=encoder.conv_layers[0].weight
actual=(a@w).detach().numpy();expected=a.numpy().astype('float64')@w.detach().numpy().astype('float64')
print('FIRST_PROJECTION_MAX_ERROR',float(np.abs(actual-expected).max()),flush=True)
for epoch in range(args.epochs):
 train(models,optimizer,source_data_train,target_data_train)
 # Preserve author's existing evaluation RNG (unregistered Dropout still active).
 for m in models:m.eval()
 with torch.no_grad():last=clf(encode(target_data_train.x,target_data_train.edge_index,args.target,encoder))
np.save(ROOT/'modern_diagnostic_last_logits.npy',last.numpy())
(ROOT/'modern_diagnostic_loss.json').write_text(json.dumps(history,indent=2))
