"""Latent Dirichlet allocation CSC storage and retained RandomState contracts."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,warnings,stat
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np,scipy,sklearn
from scipy.sparse import csr_matrix,csc_matrix,issparse
from sklearn.decomposition import LatentDirichletAllocation
import sklearn.decomposition._lda as source
from compare_lda_sparse import storage
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def clone(x):
 if not issparse(x):return x.copy()
 y=x.copy();y.indptr=x.indptr.copy();y.indices=x.indices.copy();y.data=x.data.copy()
 y.has_sorted_indices=False;y.has_canonical_format=False
 return y

def convert(x,kind,layout):
 if kind==0:return x.copy()
 if kind==1:return storage(x,layout)
 return storage(x.T,layout).T.tocsc()

def cases():
 base=dict(n_components=3,max_iter=3,batch_size=4,evaluate_every=1,max_doc_update_iter=5,random_state=7,
  doc_topic_prior=None,topic_word_prior=None,learning_decay=.7,learning_offset=10.,total_samples=1000.,perp_tol=0.,mean_change_tol=.001)
 for number,(method,kind,layout,initial,borrowed) in enumerate(itertools.product(['batch','online'],range(4),['canonical','reverse','duplicates','zeros','duplicates_reverse_zeros'],[1,2,3,9],range(2))):
  c=dict(base,learning_method=method);c['evaluate_every']=[-1,1,2][number%3];c['max_doc_update_iter']=[0,5,10][number%3]
  if number%7==0:c.update(doc_topic_prior=.2,topic_word_prior=.3,perp_tol=.1)
  if number%11==0:c['perp_tol']=1e12
  g=np.random.RandomState(51);x=g.randint(0,5,(11,7)).astype(float);x[1]=0;q=g.randint(0,5,(4,7)).astype(float)
  ops=[]
  for step,op in enumerate([initial,4,5,6,7,8,2,4,9,2,6],1):
   data=x if op in [1,2,3,9] else q;actual_kind=(step-1)%3 if kind==3 else kind
   ops.append((op,convert(data,actual_kind,layout)))
  yield dict(group='sequence',kind=kind,layout=layout,initial=initial,borrowed=borrowed,seed=[0,42,4294967295][number%3],cache=number%2,switch=number%3,params=c),ops
 for style,op in itertools.product(['capacity_nan','capacity_inf','capacity_negative','nan','inf','negative','cancelled_negative','features','zero_rows','zero_cols'],[1,2,3,4,5,6,7,8,9]):
  c=dict(base,learning_method='online',max_iter=2,max_doc_update_iter=3);x=csc_matrix(np.ones((6,7)));q=csc_matrix(np.ones((3,7)))
  if style.startswith('capacity'):
   q.data=np.r_[q.data, np.nan if style.endswith('nan') else np.inf if style.endswith('inf') else -1.];q.indices=np.r_[q.indices,np.array([0],dtype=q.indices.dtype)]
  elif style in ['nan','inf','negative']:q.data[0]={'nan':np.nan,'inf':np.inf,'negative':-1.}[style]
  elif style=='cancelled_negative':
   q=convert(np.ones((3,7)),2,'duplicates');q.data[0]=-1.;q.data[1]=2.
  elif style=='features':q=csc_matrix(np.ones((3,6)))
  elif style=='zero_rows':q=csc_matrix((0,7))
  else:q=csc_matrix((3,0))
  yield dict(group='boundary',style=style,op=op,borrowed=1,seed=42,cache=1,switch=0,params=c),[(3,x),(op,q)]
 for kind,width,op in itertools.product(range(3),[6,8],[7,8]):
  c=dict(base,learning_method='online',max_iter=2,max_doc_update_iter=3)
  x=convert(np.ones((6,7)),kind,'canonical');a=np.ones((3,width))
  if width==8:a[:,-1]=0
  q=convert(a,kind,'canonical')
  yield dict(group='perplexity_metadata',kind=kind,width=width,op=op,borrowed=1,seed=42,cache=1,switch=0,params=c),[(3,x),(op,q),(4,q),(6,q),(op,q),(7,x),(2,x),(6,x)]
 for kind,width in itertools.product(range(3),[6,8]):
  c=dict(base,learning_method='online',max_iter=2,max_doc_update_iter=3)
  x=convert(np.ones((6,7)),kind,'canonical');a=np.ones((3,width))
  if width==8:a[:,-1]=0
  q=convert(a,kind,'canonical')
  yield dict(group='partial_fitted_width_guard',kind=kind,width=width,borrowed=1,seed=42,cache=1,switch=0,params=c),[(3,x),(7,q),(2,q)]
 for kind,op in itertools.product(range(3),[4,6,7,8]):
  c=dict(base,learning_method='online',max_iter=2,max_doc_update_iter=3)
  x=convert(np.ones((6,7)),kind,'canonical');q=convert(np.ones((3,6)),kind,'canonical')
  yield dict(group='reset_then_old_width',kind=kind,op=op,borrowed=1,seed=42,cache=1,switch=0,params=c),[(3,x),(7,q),(op,x)]
 for kind,style,op in itertools.product(range(3),['wide_nonzero','wide_stored_zero'],[7,8]):
  if kind==0 and style=='wide_stored_zero':continue
  c=dict(base,learning_method='online',max_iter=2,max_doc_update_iter=3)
  x=convert(np.ones((6,7)),kind,'canonical');a=np.ones((3,8))
  if style=='wide_stored_zero':a[:,-1]=0
  q=convert(a,kind,'zeros' if style=='wide_stored_zero' else 'canonical')
  yield dict(group='vocabulary_guard',kind=kind,style=style,op=op,borrowed=1,seed=42,cache=1,switch=0,params=c),[(3,x),(op,q)]
 for op in [4,5,6,7,8]:
  yield dict(group='unfitted',op=op,borrowed=1,seed=0,cache=0,switch=0,params=dict(base,learning_method='batch')),[(op,csc_matrix(np.ones((3,7))))]

def payload(c,ops):
 p=c['params'];lines=[f"{len(ops)} {c['seed']} {c['borrowed']} {c['cache']} {c['switch']}"]
 for op,data in ops:
  n,m=data.shape;kind=2 if isinstance(data,csc_matrix) else 1 if issparse(data) else 0
  lines.extend([f'{op} {n} {m} {kind}',' '.join(str(p[k]) for k in ['n_components','max_iter','batch_size','evaluate_every','max_doc_update_iter','random_state']),
    ' '.join(str(-1 if p[k] is None else p[k]) for k in ['doc_topic_prior','topic_word_prior','learning_decay','learning_offset','total_samples','perp_tol','mean_change_tol']),p['learning_method']])
  if kind:lines.extend([str(len(data.data)),' '.join(map(str,data.indptr+1)),' '.join(map(str,data.indices+1)),' '.join(format(v,'.17g') for v in data.data)])
  else:lines.extend(' '.join(format(v,'.17g') for v in row) for row in data)
 return '\n'.join(lines)+'\n'

def reference(c,ops):
 rng=np.random.RandomState(c['seed']);other=np.random.RandomState(123)
 if c['cache']:rng.normal()
 model=LatentDirichletAllocation();out={};error=None;step=0
 try:
  with warnings.catch_warnings(),np.errstate(all='ignore'):
   warnings.simplefilter('ignore')
   for step,(op,data) in enumerate(ops,1):
    state=(other if c['switch']==1 and step>1 else rng) if c['borrowed'] else 7
    model.set_params(**dict(c['params'],random_state=state));data=clone(data);result=None;prefix=f'{step}_'
    before=tuple(a.tobytes() for a in [data.indptr,data.indices,data.data]) if issparse(data) else None
    if op==1:model.fit(data)
    elif op==2:model.partial_fit(data)
    elif op==3:result=model.fit_transform(data)
    elif op==4:result=model.transform(data)
    elif op==5:result=model.transform(data,normalize=False)
    elif op==6:result=[model.score(data)]
    elif op==7:result=[model.perplexity(data)]
    elif op==8:result=[model.perplexity(data,sub_sampling=True)]
    else:result=model.fit_transform(data,normalize=False)
    def emit(key,a):out[prefix+key]=np.asarray(a).ravel(order='F').tolist()
    if result is not None:emit('result',result)
    if before is not None:emit('input_preserved',[int(before==tuple(a.tobytes() for a in [data.indptr,data.indices,data.data]))])
    emit('components',model.components_);emit('exp_components',model.exp_dirichlet_component_)
    emit('meta',[model.n_features_in_,model.n_iter_,model.n_batch_iter_]);emit('priors',[model.doc_topic_prior_,model.topic_word_prior_]);emit('bound',[getattr(model,'bound_',np.nan)])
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
  stages=[int(line.split()[-1]) for line in run.stdout.splitlines() if line.startswith('lda_stage ')];native_step=stages[-1] if stages else None
  if error is None and run.returncode==0:
   for line in out.read_text().splitlines():
    key,*values=line.split();actual[key]=np.asarray(values,dtype=float)
   if actual.keys()!=expected.keys():diff.append('fields')
   for key in actual.keys()&expected.keys():
    got=actual[key];want=np.asarray(expected[key]);field=key.split('_',1)[1];groups+=1
    if got.shape!=want.shape:diff.append(key);continue
    if field.startswith(('tail','other')):good=np.allclose(got[:1],want[:1],atol=1e-14,rtol=1e-14) and np.array_equal(got[1:],want[1:])
    elif field in ['meta','input_preserved']:good=np.array_equal(got,want)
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
  if number%80==0:print(number+1,'CSC/stream LDA configurations checked',flush=True)
 assert sha(a.executable)==binary
 report=dict(status='failed' if any(r['differences'] for r in records) else 'passed',configurations=len(records),accepted=accepted,matching_rejections=sum(r['source_error'] is not None and not r['differences'] for r in records),groups=groups,records=records,failures=[r['index'] for r in records if r['differences']],max_absolute_errors=errors,
  versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__),source_sha256=sha(source.__file__),native_sha256=binary,validator_sha256=sha(__file__),input_sha256=ih.hexdigest(),output_sha256=oh.hexdigest())
 a.report.write_text(json.dumps(report,indent=2)+'\n');print(report['status'],len(records),'configurations;',accepted,'accepted;',len(report['failures']),'differences',flush=True)
 assert not report['failures'],report['failures'][:10]
if __name__=='__main__':main()
