"""Audit independent/chained regression head identities and frozen evidence."""
from pathlib import Path
import argparse,gc,hashlib,json,subprocess
import numpy as np
from verify_svr_composition import stored

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def oracles(data):return [hashlib.sha256(json.dumps({k:r[k] for k in ['config','source','source_error','source_error_type'] if k in r},sort_keys=True).encode()).hexdigest() for r in data['records']]

def independent(records):
 from compare_multioutput_bases import fixture
 count=expanded=duals=0;maximum=scaled=0.
 for r in records:
  if 'native' not in r:continue
  c=r['config'];x,q,y,w=fixture(c);x=x.toarray();q=q.toarray();pred,train=[np.asarray(a['data']).reshape(a['shape']) for a in r['native']['matrices']]
  scores=[]
  for weight in [np.ones(len(y)),w]:
   mean=np.sum(y*weight[:,None],axis=0)/sum(weight)
   with np.errstate(over='ignore',invalid='ignore'):
    scores.append(float(np.mean(1-np.sum((y-train)**2*weight[:,None],axis=0)/np.sum((y-mean)**2*weight[:,None],axis=0))))
  assert np.allclose(scores,r['native']['scores'],rtol=3e-11,atol=3e-11,equal_nan=True),(c,'R2')
  order=r['native']['order'];aug=q.copy()
  for j,h in enumerate(r['native']['heads']):
   coef=np.asarray(h['coef']);bias=h['values'][0];kind=c['kind'];target=order[j]
   if kind in (4,5):
    support=np.asarray(h['support'],dtype=int)
    if c['weighted']:support=np.flatnonzero(w>0)[support]
    weight=w if c['weighted'] else np.ones(len(y))
    assert np.all(abs(coef)<=1.3*weight[support]+3e-11) and abs(coef.sum())<3e-11*(1+sum(abs(coef))),c
    duals+=1
   expected=None;features=aug if c['graph'] else q
   if kind<4 or kind==6:expected=features@coef+bias
   elif not(c['input'] and c['layout']==2) and not(c['graph'] and c['cv'] and c['k']>1):
    fitted=x if not c['graph'] else np.column_stack([x,y[:,order[:j]]])
    if c['variant']==2:gram=features[:,np.asarray(h['support'],dtype=int)]
    elif c['variant']==1:gram=features@fitted[support].T
    else:gram=np.exp(-h['values'][1]*np.sum((features[:,None,:]-fitted[support][None,:,:])**2,axis=2))
    expected=gram@coef+bias
   if expected is not None:
    assert np.allclose(pred[:,target],expected,rtol=3e-10,atol=3e-10,equal_nan=True),(c,j,'expansion')
    error=abs(pred[:,target]-expected);maximum=max(maximum,float(np.max(error,initial=0)));scaled=max(scaled,float(np.max(error/(1+abs(expected)),initial=0)));expanded+=1
   if c['graph']:aug=np.column_stack([aug,pred[:,target]])
  count+=1
 assert count==1284 and expanded>2000 and duals>500,(count,expanded,duals)
 return dict(configurations=count,head_expansions=expanded,dual_constraint_heads=duals,max_expansion_error=maximum,max_scaled_expansion_error=scaled,
  method='Independent recursive coefficient/kernel predictions where canonical support geometry is available, dual boxes/equality and weighted R2; raw duplicate CSR and cross-validated nonlinear-chain geometry retain strict Source comparisons')

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--diagnostic',action='store_true');ap.add_argument('--after-cleanup',action='store_true');a=ap.parse_args();root=Path(__file__).resolve().parents[1];out=root/'validation/results/multioutput_bases'
 if a.after_cleanup:
  from verify_column_mixed import after_cleanup
  pre=read(out/'verification_before_cleanup.json');cleanup=read(out/'cleanup.json')
  assert cleanup['stored_bytes_recovered']==sum(v['stored_bytes'] for v in cleanup['executables'])
  assert all(v['stored_bytes']==pre['executable_stored_sizes'][v['path']] for v in cleanup['executables'])
  after_cleanup(out,__file__);return
 audited={};binaries={}
 def artifact(path,digest):
  path=str(Path(path).resolve());assert sha(path)==digest,path
  if path in audited:assert audited[path]==digest
  audited[path]=digest
 original=read(out/'preliminary.json');assert len(original['failures'])==4 and all(v.get('rejection') for v in original['failures'])
 expected=oracles(original)
 for path,digest in original['inputs_sha256'].items():
  p=out/'preliminary_compare_multioutput_bases.py' if Path(path)==root/'validation/compare_multioutput_bases.py' else Path(path);artifact(p,digest)
 corrected=read(out/'diagnostic_corrected.json');assert not corrected['failures'] and oracles(corrected)==expected
 for path,digest in corrected['inputs_sha256'].items():artifact(path,digest)
 certificate=independent(corrected['records'])
 for path,v in read(out/'diagnostic_binaries.json').items():artifact(path,v['sha256']);binaries[path]=v['sha256']
 if a.diagnostic:
  (out/'verification_diagnostic.json').write_text(json.dumps(dict(passed=True,independent=certificate),indent=2)+'\n');print('Multioutput bases diagnostic PASS',flush=True);return
 package=read(out/'package.json');assert package['passed']
 for path,digest in package['inputs_sha256'].items():artifact(path,digest)
 artifact(out/'package.log',package['log_sha256'])
 for path,digest in package['binaries_sha256'].items():artifact(path,digest);binaries[path]=digest
 snap=read(out/'snapshot.json');assert len(snap)==293
 for path,v in snap.items():artifact(path,v['sha256']);artifact(v['copy'],v['sha256'])
 for path,v in read(out/'consumer_artifacts.json').items():artifact(path,v['sha256']);artifact(v['copy'],v['sha256'])
 assert read(out/'package_symbols.json')['verified']
 assert read(out/'profiles_terminal.json')==[dict(profile=p,returncode=0) for p in ['checked','optimized']]
 summaries={}
 for profile in ['checked','optimized']:
  data=read(out/(profile+'.json'));assert data['status']=='complete'
  for path,digest in {**data['inputs_sha256'],**data['objects_sha256']}.items():artifact(path,digest)
  for v in data['binaries'].values():artifact(v['path'],v['sha256']);binaries[v['path']]=v['sha256']
  assert len(data['native'])==9 and all(v['returncode']==0 for v in data['native'])
  assert len(data['guards'])==1 and data['guards'][0]['returncode'] and data['guards'][0]['expected'] in data['guards'][0]['stdout']
  memory=read(data['memory']['path']);assert memory['passed'];artifact(data['memory']['path'],data['memory']['sha256'])
  suites={}
  for name,v in data['audits'].items():
   artifact(v['path'],v['sha256']);report=read(v['path'])
   if name=='bases':
    assert not report['failures'] and oracles(report)==expected
    for path,digest in report['inputs_sha256'].items():artifact(path,digest)
    independent(report['records']);suites[name]=dict(configurations=report['configurations'],accepted=report['accepted'],rejected=report['rejected'])
   else:
    assert report['checks'] and all(v['passed'] for v in report['checks']);suites[name]=dict(fixtures=report['fixtures'],groups=len(report['checks']))
   del report;gc.collect()
  summaries[profile]=dict(suites=suites,peak_working_set_bytes=memory['peak_working_set_bytes'])
 source={};unchanged=[]
 for path in subprocess.run(['git','ls-files','src'],cwd=root,capture_output=True,text=True,check=True).stdout.splitlines():
  source[str((root/path).resolve())]=sha(root/path)
  if path=='src/sklearn_multioutput.f90':continue
  old=subprocess.run(['git','show','f5fcbf4:'+path],cwd=root,capture_output=True,check=True).stdout
  assert old.replace(b'\r\n',b'\n')==(root/path).read_bytes().replace(b'\r\n',b'\n'),path;unchanged.append(path)
 assert len(unchanged)==289,len(unchanged)
 (out/'verification.json').write_text(json.dumps(dict(passed=True,after_cleanup=False,profiles=summaries,independent=certificate,snapshot_files=293,baseline='f5fcbf4',unchanged_native_sources=unchanged,source_sha256=source,
  executables=binaries,executable_sizes={p:Path(p).stat().st_size for p in binaries},executable_stored_sizes={p:stored(p) for p in binaries},audited_artifacts_sha256=audited,
  evidence_sha256={str(p.resolve()):sha(p) for p in out.rglob('*') if p.is_file() and p.name!='verification.json'},verifier_sha256=sha(__file__)),indent=2)+'\n')
 print('Multioutput bases verification PASS',flush=True)

if __name__=='__main__':main()
