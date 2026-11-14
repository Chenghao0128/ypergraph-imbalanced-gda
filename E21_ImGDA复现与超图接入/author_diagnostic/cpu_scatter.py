import torch
def scatter_add(src,index,dim=0,out=None,dim_size=None):
 if out is None:
  shape=list(src.shape);shape[dim]=int(index.max())+1 if dim_size is None else dim_size
  out=src.new_zeros(shape)
 if index.ndim==1 and src.ndim>1:
  shape=[1]*src.ndim;shape[dim]=-1;index=index.view(shape).expand_as(src)
 return out.scatter_add_(dim,index,src)
