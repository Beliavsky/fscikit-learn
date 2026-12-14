"""Raw old/new Nystroem normalization/projections versus unmodified sklearn."""
from pathlib import Path
import argparse,collections,hashlib,json,os,subprocess
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
import scipy,scipy.linalg._flapack,sklearn
import compare_nystroem as dense
import compare_nystroem_csr as sparse
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def parse(stdout):
 result=[];fields=None;lines=iter(stdout.splitlines())
 for line in lines:
  parts=line.split()
  if not parts:continue
  if parts[0]=='BEGIN':
   assert fields is None and int(parts[1])==len(result)+1;fields={}
  elif parts[0]=='END':
   assert int(parts[1])==len(result)+1;result.append(fields);fields=None
  else:
   assert fields is not None and parts[0] not in fields
   values=np.fromstring(next(lines),sep=' ');assert len(values)==int(parts[1]);fields[parts[0]]=values
 assert fields is None
 return result

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--dense',type=Path,required=True);ap.add_argument('--csr',type=Path,required=True);ap.add_argument('--baseline-dense',type=Path,required=True);ap.add_argument('--baseline-csr',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
 root=Path(sklearn.__file__).parent
 dependencies=[Path(__file__),Path(dense.__file__),Path(sparse.__file__),Path(__file__).with_name('compare_csr_projections.py'),root/'kernel_approximation.py',root/'metrics/pairwise.py',root/'utils/validation.py',Path(scipy.linalg._flapack.__file__),Path(np._core._multiarray_umath.__file__)]
 frozen={str(p):sha(p) for p in dependencies};records={};evidence={};inputs=hashlib.sha256()
 for storage,module,current,baseline in [('dense',dense,a.dense,a.baseline_dense),('csr',sparse,a.csr,a.baseline_csr)]:
  cases=list(module.fixtures());expected=[module.oracle(c) for c in cases]
  wire=str(len(cases))+'\n'+''.join(module.payload(c,x) for c,x in zip(cases,expected));inputs.update(wire.encode())
  for label,exe in [('baseline',baseline),('current',current)]:
   binary=sha(exe);p=subprocess.run([str(exe)],input=wire,text=True,capture_output=True)
   assert p.returncode==0,(storage,label,p.stdout[-2000:],p.stderr[-2000:])
   native=parse(p.stdout);assert len(native)==len(cases)
   differences=[];groups=0;errors={};counts=collections.Counter()
   for index,(c,w,got) in enumerate(zip(cases,expected,native)):
    want=w[3];assert got.keys()==want.keys()|{'svd_u','svd_v'}
    for field,target in want.items():
     target=np.asarray(target).ravel(order='F');values=got[field];assert values.shape==target.shape,(storage,index,field)
     groups+=1
     exact=field in ['indices','components','component_shape','component_ptr','component_idx','component_data','metadata','preserved','repeat','svd_status']
     passed=np.array_equal(values,target) if exact else np.allclose(values,target,rtol=3.e-8,atol=3.e-8,equal_nan=True)
     error=float(np.max(abs(values-target)/(1+abs(target)))) if values.size else 0.
     errors[field]=max(errors.get(field,0),error)
     assert np.isfinite(values).all(),(storage,index,field)
     if exact:assert passed,(storage,label,index,c,field)
     if not passed:
      counts[field]+=1;differences.append(dict(storage=storage,index=index,case=c,field=field,max_scaled_error=error))
   assert sha(exe)==binary
   records[storage+'_'+label]=dict(configurations=len(cases),groups=groups,difference_groups=len(differences),difference_counts=dict(counts),differences=differences,max_scaled_errors=errors,executable_sha256=binary)
   print(storage,label,len(cases),'configurations;',groups,'groups;',len(differences),'raw differences',flush=True)
  key=lambda d:(d['index'],d['field'])
  old={key(d) for d in records[storage+'_baseline']['differences']};new={key(d) for d in records[storage+'_current']['differences']}
  evidence[storage]=dict(resolved=len(old-new),new=len(new-old),retained=len(old&new),resolved_groups=sorted(old-new),new_groups=sorted(new-old))
 assert all(sha(path)==h for path,h in frozen.items())
 report=dict(status='validated_with_recorded_raw_differences',sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,records=records,changes=evidence,source_and_validator_hashes=frozen,input_sha256=inputs.hexdigest(),sign_or_basis_substitution=False)
 a.report.write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
