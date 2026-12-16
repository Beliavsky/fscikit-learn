"""Deterministic valid/custom metrics exercised through real sklearn calls."""
import math,itertools
import numpy as np
from scipy.sparse import csr_matrix,issparse

def dense_row(x):return x.toarray().ravel() if issparse(x) else x

def euclidean(a,b):
 a,b=dense_row(a),dense_row(b);s=0.
 for x,y in zip(a,b):d=float(x)-float(y);s+=d*d
 return math.sqrt(s)

def weighted_l1(a,b):
 a,b=dense_row(a),dense_row(b);s=0.
 for j,(x,y) in enumerate(zip(a,b)):s+=(j+1)/(len(a)+1)*abs(float(x)-float(y))
 return s

def positive_diagonal(a,b):return 1.+weighted_l1(a,b)

def directed(a,b):
 a,b=dense_row(a),dense_row(b)
 return weighted_l1(a,b)+.01*(float(a[0])-float(b[0]))

METRICS=[euclidean,weighted_l1,positive_diagonal,directed]

def stored(x,layout):
 c=csr_matrix(x)
 if layout==1:return c
 vals=[];cols=[];ptr=[0]
 for i in range(len(x)):
  ids=list(range(c.indptr[i],c.indptr[i+1]))[::-1]
  for k in ids:
   if layout==3:vals.extend([c.data[k]*.25,c.data[k]*.75]);cols.extend([c.indices[k]]*2)
   else:vals.append(c.data[k]);cols.append(c.indices[k])
  if layout==3:vals.append(0.);cols.append(0)
  ptr.append(len(vals))
 return csr_matrix((vals,cols,ptr),shape=x.shape)

def fixtures():
 rng=np.random.RandomState(915)
 for n,p,k in [(5,2,2),(23,4,3),(31,17,7)]:
  x=rng.normal(size=(n,p));x[rng.random_sample(x.shape)<.35]=0;x[-1]=x[0]
  for metric,alg,layout,radius,method,fraction in itertools.product(range(4),['auto','brute','kd_tree','ball_tree'],range(4),[0.,1.5,np.inf],['xi','dbscan'],[False,True]):
   data=stored(x,layout) if layout else x.copy()
   case=dict(n=n,p=p,k=k,variant=metric,algorithm=alg,storage=layout,radius=str(radius),method=method,fraction=fraction)
   count=.2 if fraction else k
   kw=dict(min_samples=count,max_eps=radius,metric=METRICS[metric],metric_params=None,p=2.,algorithm=alg,leaf_size=3)
   header=f'{n} {p} {layout} {metric} {alg} {radius} {k} {int(fraction)} {method}\n'
   text=header+'\n'.join(' '.join(format(v,'.17g') for v in row) for row in x)+'\n'
   if layout:
    text+=str(data.nnz)+'\n'+'\n'.join(' '.join(map(str,v)) for v in [data.indptr+1,data.indices+1,data.data])+'\n'
   yield case,kw,data,text
