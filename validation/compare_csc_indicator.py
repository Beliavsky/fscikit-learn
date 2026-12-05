"""CSC MissingIndicator raw Boolean storage and typed logical/canonical adapters."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy
import scipy.sparse as sp
import sklearn
from sklearn.impute import MissingIndicator
from compare_csr_projections import sparse

def config(**kw):return dict(seed=0,style=1,fit=1,output=1,features=0,err=1,qfeatures=0,qerr=1,action=0,refit=1,input_kind=1,marker=np.nan,tail=0,scenario='random')|kw

def fixtures():
 for seed,style,fit,features,err,output in itertools.product([0,42],[0,1,2],[1,2],[0,1],[0,1],[0,1,2]):yield config(seed=seed,style=style,fit=fit,features=features,qfeatures=features,err=err,qerr=err,output=output)
 for fit,output,features in itertools.product([0,3],[0,1,2],[0,1]):yield config(fit=fit,output=output,features=features,qfeatures=features,qerr=0)
 for fit in [0,1,2,3]:yield config(fit=fit,output=0,input_kind=0,qerr=0)
 for features,qfeatures,qerr,output in itertools.product([0,1],[0,1],[0,1],[0,1,2]):yield config(features=features,qfeatures=qfeatures,qerr=qerr,output=output,scenario='new')
 for scenario,features,output in itertools.product(['none','all','zero','duplicates'],[0,1],[0,1,2]):yield config(scenario=scenario,features=features,qfeatures=features,output=output,qerr=0)
 for tail,output in itertools.product([1,2,3,4,5],[0,1,2]):yield config(tail=tail,output=output,qerr=0)
 for output in [0,1,2]:yield config(marker=-999.,output=output,qerr=0)
 for scenario in ['infinite','bad_nan','empty','width','zero_marker','bad_features','unfitted']:yield config(scenario=scenario)

def inputs(c):
 arrays=[sp.csc_matrix(sparse(3,n,c['style'],c['seed']+i).T) for i,n in enumerate([12,5])]
 for a in arrays:a.data[::4]=c['marker']
 if c['scenario']=='new':arrays[0].data[:]=2.
 if c['scenario']=='none':
  for a in arrays:a.data[:]=2.
 if c['scenario']=='all':
  for a in arrays:a.data[:]=c['marker']
 if c['scenario']=='zero':
  for a in arrays:a.data[:]=0.
 if c['scenario']=='duplicates':arrays=[sp.csc_matrix(([np.nan,np.nan,2.],[1,1,0],[0,3]),shape=(2,1)),sp.csc_matrix(([np.nan,np.nan,2.],[0,0,1],[0,3]),shape=(2,1))]
 if c['tail']:
  a=arrays[1] if c['tail']==4 else arrays[0];a.indices=np.r_[a.indices,0];a.data=np.r_[a.data,99. if c['tail']==1 else np.nan if c['tail'] in [3,5] else np.inf]
  if c['tail']==5:c['marker']=-999.;arrays[0].data[:-1]=2.;arrays[1].data[:]=2.
 if c['scenario']=='infinite':arrays[0].data[0]=np.inf
 if c['scenario']=='bad_nan':c['marker']=-999.
 if c['scenario']=='empty':arrays[0]=sp.csc_matrix((0,3))
 if c['scenario']=='width':arrays[1]=arrays[1][:,:-1]
 if c['scenario']=='zero_marker':c['marker']=0.
 if c['scenario']=='bad_features':c['features']=2
 if c['scenario']=='unfitted':c['action']=1
 return arrays

def put(f,prefix,a):
 sparse=sp.issparse(a);f.update({prefix+'_shape':a.shape,prefix+'_ptr':a.indptr.copy()+1 if sparse else [],prefix+'_idx':a.indices.copy()+1 if sparse else [],prefix+'_data':a.data.copy() if sparse else a.copy()})

def canonical(mask):
 result=mask.tocsr();result.sum_duplicates();return result.astype(float)

def oracle(c,arrays):
 x,q=arrays;mode=['missing-only','all','bad'][c['features']]
 m=MissingIndicator(missing_values=c['marker'],features=mode,error_on_new=bool(c['err']),sparse=False if c['output']==0 else True)
 target=x.toarray() if c['fit']==0 else x.tocsr() if c['fit']==3 else x;f={};state=np.random.get_state()
 with warnings.catch_warnings():
  warnings.simplefilter('ignore')
  if c['action']==1:m.transform(q)
  if c['fit']==2:m.fit_transform(target)
  else:m.fit(target)
  f.update(features=m.features_+1,metadata=[m.n_features_in_],names=[code for name in m.get_feature_names_out() for code in [*map(ord,name),0]])
  train=m.transform(x);put(f,'train',canonical(train) if c['output']==2 else train)
  m.features=['missing-only','all'][c['qfeatures']];m.error_on_new=bool(c['qerr'])
  result=m.transform(q.toarray() if c['input_kind']==0 else q)
  put(f,'result',canonical(result) if c['output']==2 else result)
  if c['refit']:
   m.fit(q);f['refit_features']=m.features_+1;f['refit_metadata']=[m.n_features_in_]
  put(f,'input',x);put(f,'query',q)
  assert all(np.array_equal(a,b) for a,b in zip(state,np.random.get_state()));f['preserved']=[1]
 return f

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
 import sklearn.impute._base as source
 import compare_csr_projections as shared
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();frozen={str(p.resolve()):sha(p) for p in [a.executable,Path(__file__),Path(source.__file__),Path(shared.__file__)]};records=[];groups=0
 with tempfile.TemporaryDirectory(prefix='fsklearn-csc-indicator-inputs-') as directory:
  inp=Path(directory)/'input.txt';out=Path(directory)/'output.txt'
  for number,c in enumerate(fixtures()):
   arrays=inputs(c);lines=['1',' '.join(str(c[k]) for k in ['fit','output','features','err','qfeatures','qerr','action','refit','input_kind'])+f" {c['marker']:.17g}"]
   for x in arrays:lines += [f'{x.shape[0]} {x.shape[1]} {len(x.data)}',' '.join(map(str,x.indptr+1)),' '.join(map(str,x.indices+1)),' '.join(format(v,'.17g') for v in x.data)]
   inp.write_text('\n'.join(lines)+'\n');error=None;expected=None
   try:expected=oracle(c,arrays)
   except (ValueError,TypeError,AttributeError,AssertionError,IndexError) as e:error=str(e)
   p=subprocess.run([str(a.executable.resolve()),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True);differences=[]
   if (error is not None)!=bool(p.returncode):differences.append('rejection')
   if error is not None and p.returncode and ('fscikit-learn:' not in p.stdout or 'SIGFPE' in p.stderr):differences.append('guard diagnostic')
   if error is None and p.returncode==0:
    actual={};lines=iter(out.read_text().splitlines())
    for line in lines:
     words=line.split()
     if words and words[0] not in ['BEGIN','END']:
      actual[words[0]]=np.fromstring(next(lines),sep=' ');assert len(actual[words[0]])==int(words[1])
    assert actual.keys()==expected.keys(),(number,actual.keys(),expected.keys())
    for field,wanted in expected.items():
     wanted=np.asarray(wanted).ravel(order='F');value=actual[field];groups+=1
     if not np.array_equal(value,wanted,equal_nan=True):differences.append(field)
     elif not np.array_equal(np.signbit(value[wanted==0]),np.signbit(wanted[wanted==0])):differences.append(field+' zero signs')
   records.append(dict(case=number,config=c,source_error=error,differences=differences,stdout=p.stdout,stderr=p.stderr))
 assert frozen=={p:sha(p) for p in frozen};failures=[r['case'] for r in records if r['differences']]
 a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(dict(configurations=len(records),comparison_groups=groups,failures=failures,paired_rejections=sum(r['source_error'] is not None and not r['differences'] for r in records),records=records,inputs_sha256=frozen,versions=dict(sklearn=sklearn.__version__,scipy=scipy.__version__,numpy=np.__version__)),indent=2)+'\n')
 print('CSC MissingIndicator:',len(records),'cases; failures:',failures,flush=True);raise SystemExit(bool(failures))
if __name__=='__main__':main()
