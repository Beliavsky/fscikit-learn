"""Pinned kernel-map output names, mutation and owned-refit lifecycles."""
from pathlib import Path
import copy,io,itertools,json,warnings
import numpy as np
import sklearn,scipy
from scipy.sparse import csr_matrix
from sklearn.kernel_approximation import RBFSampler,SkewedChi2Sampler,AdditiveChi2Sampler,Nystroem,PolynomialCountSketch
OUT=Path(__file__).resolve().parents[1]/'validation/results/kernel_names'
CLASSES=[RBFSampler,SkewedChi2Sampler,AdditiveChi2Sampler,Nystroem,PolynomialCountSketch]
INPUTS=['a','beta value','','angle+speed',*[f'long_input_identifier_{i}' for i in range(4,12)]]
def oracle():
 assert (sklearn.__version__,np.__version__,scipy.__version__)==('1.6.1','2.2.6','1.15.3')
 OUT.mkdir(exist_ok=True);entries=[];notes=set()
 for family,k,storage in itertools.product(range(5),[1,3,12],range(2)):
  if family==1 and storage:continue
  x=np.abs(np.random.RandomState(3721+family).normal(size=(8,12)));data=csr_matrix(x) if storage else x
  opts=dict(sample_steps=k,sample_interval=.4) if family==2 else dict(n_components=k,random_state=0)
  model=CLASSES[family](**opts)
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always');model.fit(data)
  notes.update(str(w.message) for w in caught)
  stream=io.StringIO();stream.write(f'{family} {k} {storage}\n');stream.write(' '.join(format(v,'.17g') for v in x.ravel(order='F'))+'\n')
  for name in INPUTS:stream.write(name+'\n')
  def emit(m,inputs=None):
   names=m.get_feature_names_out(inputs);stream.write(str(len(names))+'\n')
   for name in names:stream.write(name+'\n')
  emit(model);emit(model,INPUTS)
  if family==2:model.sample_steps=2
  else:model.n_components=1
  emit(model);owned=copy.deepcopy(model)
  model.fit(data[:,:5]);emit(owned);emit(owned,INPUTS);emit(model,INPUTS[:5])
  entries.append(stream.getvalue())
 guards=[]
 for family,cls in enumerate(CLASSES):
  for mode in ['unfitted','width']:
   model=cls()
   if mode=='width':
    with warnings.catch_warnings(record=True):
     warnings.simplefilter('always');model.fit(x)
   try:model.get_feature_names_out(['bad'] if mode=='width' else None)
   except (ValueError,AttributeError) as exc:guards.append(dict(family=family,mode=mode,error=type(exc).__name__,message=str(exc)))
   else:raise AssertionError('Source guard accepted')
 (OUT/'reference.txt').write_text(str(len(entries))+'\n'+''.join(entries))
 summary=dict(configurations=len(entries),accepted=len(entries),rejected=[],guards=guards,warnings=sorted(notes),versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__))
 (OUT/'source_summary.json').write_text(json.dumps(summary,indent=2)+'\n');return summary
if __name__=='__main__':print(oracle()['accepted'],'kernel-map naming lifecycles')
