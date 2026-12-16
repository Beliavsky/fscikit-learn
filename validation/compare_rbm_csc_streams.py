"""RBM constructor versus retained sampling streams and CSC conversion."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,warnings,stat
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np,scipy,sklearn
from scipy.sparse import csr_matrix,csc_matrix,issparse
from sklearn.neural_network import BernoulliRBM
import sklearn.neural_network._rbm as source
from compare_rbm import sparse_data
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def clone(x):
 if not issparse(x):return x.copy()
 y=x.copy();y.indptr=x.indptr.copy();y.indices=x.indices.copy();y.data=x.data.copy()
 y.has_sorted_indices=False;y.has_canonical_format=False
 return y

def convert(x,kind,layout):
 if kind==0:return x.copy()
 if kind==1:return sparse_data(x,layout)
 return sparse_data(x.T,layout).T.tocsc()

def cases():
 for number,(kind,layout,initial,pattern) in enumerate(itertools.product(range(4),['canonical','reverse','duplicates','zeros','cancellation'],[1,2,3],range(4))):
  c=dict(n_components=[1,3,5][number%3],batch_size=[1,4,20][number%3],n_iter=[0,2,3][number%3],random_state=7,learning_rate=[.001,.1,1.][number%3])
  g=np.random.RandomState(51);x=(g.uniform(size=(13,5))<.4).astype(float);q=(g.uniform(size=(4,5))<.6).astype(float)
  if number%7==0:x=g.uniform(-2,3,size=x.shape);q=g.uniform(-2,3,size=q.shape)
  ops=[]
  for step,op in enumerate([initial,4,6,6,5,5,2,1,5,2,6,3,6,5],1):
   selected=0 if pattern==0 else 1
   if pattern==2:selected=1 if step<=3 or step>=12 else 2 if step<=9 else 0
   if pattern==3 and step>5 and op in [2,5]:selected=0
   data=x if op in [1,2,3] else q;actual_kind=(step-1)%3 if kind==3 else kind
   ops.append((op,convert(data,actual_kind,layout),selected))
  yield dict(group='sequence',kind=kind,layout=layout,initial=initial,pattern=pattern,seed=[0,42,4294967295][number%3],cache=number%2,params=c),ops
 for kind,style,op in itertools.product(range(3),['nan','inf','empty','features'],range(1,7)):
  c=dict(n_components=3,batch_size=4,n_iter=2,random_state=7,learning_rate=.1);x=convert(np.ones((6,5)),kind,'canonical');q=np.ones((3,5))
  if style=='nan':q[0,0]=np.nan
  if style=='inf':q[0,0]=np.inf
  if style=='empty':q=q[:0]
  if style=='features':q=q[:,:4]
  yield dict(group='boundary',kind=kind,style=style,op=op,seed=42,cache=1,params=c),[(1,x,1),(op,convert(q,kind,'canonical'),2)]
 for tail,op in itertools.product([np.nan,np.inf,-1.],range(1,7)):
  c=dict(n_components=3,batch_size=4,n_iter=2,random_state=7,learning_rate=.1);x=csc_matrix(np.ones((6,5)));q=csc_matrix(np.ones((3,5)))
  q.data=np.r_[q.data,tail];q.indices=np.r_[q.indices,np.array([0],dtype=q.indices.dtype)]
  yield dict(group='capacity',tail=str(tail),op=op,seed=42,cache=1,params=c),[(1,x,1),(op,q,2)]

def payload(c,ops):
 lines=[f"{len(ops)} {c['seed']} {c['cache']}"];p=c['params']
 for op,data,selected in ops:
  n,m=data.shape;kind=2 if isinstance(data,csc_matrix) else 1 if issparse(data) else 0
  lines.extend([f'{op} {n} {m} {kind} {selected}',' '.join(str(p[k]) for k in ['n_components','batch_size','n_iter','random_state','learning_rate'])])
  if kind:lines.extend([str(len(data.data)),' '.join(map(str,data.indptr+1)),' '.join(map(str,data.indices+1)),' '.join(format(v,'.17g') for v in data.data)])
  else:lines.extend(' '.join(format(v,'.17g') for v in row) for row in data)
 return '\n'.join(lines)+'\n'

def reference(c,ops):
 rng=np.random.RandomState(c['seed']);other=np.random.RandomState(123)
 if c['cache']:rng.normal()
 model=BernoulliRBM();out={};error=None;step=0
 try:
  with warnings.catch_warnings(),np.errstate(all='ignore'):
   warnings.simplefilter('ignore')
   for step,(op,data,selected) in enumerate(ops,1):
    state=[7,rng,other][selected];model.set_params(**dict(c['params'],random_state=state));data=clone(data);result=None;prefix=f'{step}_'
    before=tuple(a.tobytes() for a in [data.indptr,data.indices,data.data]) if issparse(data) else None
    if op==1:model.fit(data)
    elif op==2:model.partial_fit(data)
    elif op==3:result=model.fit_transform(data)
    elif op==4:result=model.transform(data)
    elif op==5:result=model.gibbs(data)
    else:result=model.score_samples(data)
    def emit(key,a):out[prefix+key]=np.asarray(a).ravel(order='F').tolist()
    if result is not None:emit('result',result)
    if before is not None:emit('input_preserved',[int(before==tuple(a.tobytes() for a in [data.indptr,data.indices,data.data]))])
    emit('components',model.components_);emit('hidden',model.intercept_hidden_);emit('visible',model.intercept_visible_);emit('chain',model.h_samples_);emit('features',[model.n_features_in_])
    for j in range(1,4):
     emit('tail'+str(j),[rng.normal(),rng.uniform(),float(rng.randint(0,2**32,dtype=np.uint32))])
     emit('other'+str(j),[other.normal(),other.uniform(),float(other.randint(0,2**32,dtype=np.uint32))])
 except Exception as exc:error=type(exc).__name__+': '+str(exc)
 return out,error,step

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
 binary=sha(a.executable);records=[];errors={};groups=accepted=0;ih=hashlib.sha256();oh=hashlib.sha256()
 for number,(c,ops) in enumerate(cases()):
  text=payload(c,ops);ih.update(text.encode());inp=a.report.with_suffix('.in');out=a.report.with_suffix('.out');inp.write_text(text)
  run=subprocess.run([str(a.executable),str(inp),str(out)],text=True,capture_output=True);oh.update((out.read_text() if out.exists() else '').encode())
  expected,error,source_step=reference(c,ops);diff=[];actual={}
  stages=[int(line.split()[-1]) for line in run.stdout.splitlines() if line.startswith('rbm_stage ')];native_step=stages[-1] if stages else None
  if error is None and run.returncode==0:
   for line in out.read_text().splitlines():
    key,*values=line.split();actual[key]=np.asarray(values,dtype=float)
   if actual.keys()!=expected.keys():diff.append('fields')
   for key in actual.keys()&expected.keys():
    got=actual[key];want=np.asarray(expected[key]);field=key.split('_',1)[1];groups+=1
    if got.shape!=want.shape:diff.append(key);continue
    if field.startswith(('tail','other')):good=np.allclose(got[:1],want[:1],atol=1e-14,rtol=1e-14) and np.array_equal(got[1:],want[1:])
    elif field in ['features','input_preserved']:good=np.array_equal(got,want)
    else:good=np.allclose(got,want,rtol=3e-8,atol=3e-8,equal_nan=True)
    mask=np.isfinite(got)&np.isfinite(want);errors[field]=max(errors.get(field,0),float(np.max(abs(got[mask]-want[mask]),initial=0)))
    if not good:diff.append(key)
   accepted+=1
  elif error is None or run.returncode!=1 or native_step!=source_step or 'fscikit-learn:' not in run.stdout:diff.append('rejection')
  if 'SIGFPE' in run.stderr or 'Fortran runtime error' in run.stderr:diff.append('unsafe_native_exit')
  records.append(dict(index=number,config=c,source_error=error,source_step=source_step,native_step=native_step,returncode=run.returncode,differences=sorted(diff)))
  if not diff:
   for suffix in ['.in','.out','.expected.json','.stderr']:
    old=a.report.with_name(a.report.stem+'_case_'+str(number)).with_suffix(suffix)
    if old.exists():
     assert old.resolve().parent==a.report.resolve().parent and not old.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
     old.unlink()
  if diff:
   dest=a.report.with_name(a.report.stem+'_case_'+str(number));dest.with_suffix('.in').write_text(text);dest.with_suffix('.out').write_text(out.read_text() if out.exists() else '');dest.with_suffix('.expected.json').write_text(json.dumps(expected,indent=2));dest.with_suffix('.stderr').write_text(run.stderr)
  if number%80==0:print(number+1,'CSC/stream RBM configurations checked',flush=True)
 assert sha(a.executable)==binary
 report=dict(status='failed' if any(r['differences'] for r in records) else 'passed',configurations=len(records),accepted=accepted,matching_rejections=sum(r['source_error'] is not None and not r['differences'] for r in records),groups=groups,records=records,failures=[r['index'] for r in records if r['differences']],max_absolute_errors=errors,
  versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__),source_sha256=sha(source.__file__),native_sha256=binary,validator_sha256=sha(__file__),input_sha256=ih.hexdigest(),output_sha256=oh.hexdigest())
 a.report.write_text(json.dumps(report,indent=2)+'\n');print(report['status'],len(records),'configurations;',accepted,'accepted;',len(report['failures']),'differences',flush=True)
 assert not report['failures'],report['failures'][:10]
if __name__=='__main__':main()
