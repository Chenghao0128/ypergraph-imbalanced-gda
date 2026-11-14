import torch,json
from pathlib import Path
torch.manual_seed(123)
z=[torch.randn(5,7,dtype=torch.float64,requires_grad=True) for _ in range(4)]
a=[x.exp().sum() for x in z];direct=torch.log1p((a[0]+a[1])*(a[2]+a[3]));ls=[torch.logsumexp(x.flatten(),0) for x in z];stable=torch.nn.functional.softplus(torch.logaddexp(ls[0],ls[1])+torch.logaddexp(ls[2],ls[3]));g1=torch.autograd.grad(direct,z,retain_graph=True);g2=torch.autograd.grad(stable,z)
assert torch.allclose(direct,stable,atol=1e-12,rtol=1e-12) and all(torch.allclose(a,b,atol=1e-12,rtol=1e-12) for a,b in zip(g1,g2))
h=[x.detach()*1000 for x in z];lh=[torch.logsumexp(x.flatten(),0) for x in h];large=torch.nn.functional.softplus(torch.logaddexp(lh[0],lh[1])+torch.logaddexp(lh[2],lh[3]));assert torch.isfinite(large)
Path(__file__).with_name('log_reduction_verification.json').write_text(json.dumps(dict(value_error=float(abs(direct-stable)),max_gradient_error=max(float((a-b).abs().max()) for a,b in zip(g1,g2)),large_input_finite=True,identity='log(1+(sumexp(a)+sumexp(b))*(sumexp(c)+sumexp(d))) = softplus(logaddexp(LSE(a),LSE(b))+logaddexp(LSE(c),LSE(d)))'),indent=2))
print('PASS value and gradients; no normalization or scalar-reduction change')
