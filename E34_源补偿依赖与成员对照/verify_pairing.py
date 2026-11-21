"""Check unchanged scale=1 first training step against E33 history."""
import json
import random
import numpy as np
import torch
import study as st

records=[]
for task in st.TASKS:
    p,s,t,g,rebuilt=st.data(task)
    random.seed(0);np.random.seed(0)
    enc,clf,initial=st.model(g,rebuilt,1.)
    opt=torch.optim.Adam(list(enc.parameters())+list(clf.parameters()),lr=.01,weight_decay=.001)
    anchors=[st.m.sampling_anchor_nodes(st.m.source_data(g,rebuilt),200,v) for v in (False,True)]
    enc.train();clf.train();opt.zero_grad()
    ls,lt,gs,gt=st.m.encode_views(enc,clf,g,1,'baseline')
    ce=torch.nn.functional.cross_entropy(clf(gs),s['y'])
    cb=st.m.cross_branch_prototype_contrastive_loss(*anchors,ls,gs,s['y'],s['full_counts'],.5)
    cd=st.m.cross_domain_contrastive_loss(*anchors,ls,gs,lt+gt,s['y'])
    loss=ce+cb+cd
    ck=torch.load(st.OLD/task/'checkpoint_0200.pt',weights_only=False)
    assert float(loss.detach())==ck['history'][0]['loss']
    # No target labels used; this replay is a training-protocol check only.
    loss.backward()
    def norm(params):
        return float(torch.sqrt(sum(v.grad.square().sum() for v in params if v.grad is not None)))
    records.append(dict(task=task,first_loss_exact=True,loss=float(loss.detach()),ce=float(ce.detach()),cb=float(cb.detach()),cd=float(cd.detach()),initial_hash=initial,first_step_compensation_gradient_norm=norm(enc.compensation_layers.parameters()),first_step_convolution_gradient_norm=norm(enc.conv_layers.parameters()),compensation_parameters=sum(v.numel() for v in enc.compensation_layers.parameters()),all_parameters=sum(v.numel() for model in (enc,clf) for v in model.parameters())))
(st.ROOT/'pairing_verification.json').write_text(json.dumps(records,indent=2))
print(json.dumps(records,indent=2))
