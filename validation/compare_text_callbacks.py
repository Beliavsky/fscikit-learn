"""Typed preprocessing/tokenization/analyzer pipelines versus sklearn text vectorizers."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy,sklearn
from sklearn.feature_extraction.text import CountVectorizer,TfidfVectorizer,HashingVectorizer
import sklearn.feature_extraction.text as text_source

DOCUMENTS=['Aa|B|stop|é','B|Aa|a','stop|B|B','','x|  |y|Aa','CAFÉ|z|é','b |the |stop ']
def prepare(doc):return 'Prefix|'+doc
def accent_prepare(doc):return 'ACC|'+doc
def split_pipe(doc):return doc.split('|')
def raw_analyzer(doc):return [doc,'','RAW']


def configurations():
 extra=[]
 for i,values in enumerate(itertools.product(range(3),range(4),range(2),range(2),range(2),range(3),range(3))):
  c=dict(zip(['family','kind','pre','tok','lower','accent','stops'],values))
  c.update(gmin=[1,1,2][i%3],gmax=[1,2,3][i%3],norm=i%3,binary=i%2,maximum=3 if i%5==0 and c['family'] else 0)
  yield c
  if c['accent']==0:extra.append(dict(c,accent=3))
 yield from extra


def oracle(c):
 options=dict(analyzer=raw_analyzer if c['kind']==3 else ['word','char','char_wb'][c['kind']],
   preprocessor=prepare if c['pre'] else None,tokenizer=split_pipe if c['tok'] else None,
   lowercase=bool(c['lower']),strip_accents=[None,'ascii','unicode',accent_prepare][c['accent']],
   stop_words=[None,['stop','b'],'english'][c['stops']],ngram_range=(c['gmin'],c['gmax']),binary=bool(c['binary']))
 norm=[None,'l1','l2'][c['norm']]
 if c['family']==0:model=HashingVectorizer(n_features=31,norm=norm,**options)
 elif c['family']==1:model=CountVectorizer(max_features=c['maximum'] or None,**options)
 else:model=TfidfVectorizer(max_features=c['maximum'] or None,norm=norm,**options)
 matrix=model.fit_transform(DOCUMENTS)
 return dict(shape=list(matrix.shape),indptr=matrix.indptr.tolist(),indices=matrix.indices.tolist(),data=matrix.data.tolist(),
   names=model.get_feature_names_out().tolist() if c['family'] else [],idf=model.idf_.tolist() if c['family']==2 else [],
   tokens=[model.build_analyzer()(doc) for doc in DOCUMENTS])


def encode(c):
 keys=['family','kind','pre','tok','lower','accent','stops','gmin','gmax','norm','binary','maximum']
 value=str(len(DOCUMENTS))+' '+' '.join(str(c[k]) for k in keys)+'\n'
 for doc in DOCUMENTS:
  data=doc.encode('utf8');value+=str(len(data))+'\n'
  if data:value+=' '.join(str(v) for v in data)+'\n'
 return value


def parse(lines,records):
 cursor=iter(lines)
 def read_string():
  length=int(next(cursor));return bytes(map(int,next(cursor).split())).decode('utf8') if length else ''
 for i,r in enumerate(records):
  ident,n,m,nnz,names,idf=map(int,next(cursor).split());assert ident==i+1
  value=dict(shape=[n,m],indptr=np.fromstring(next(cursor),sep=' ',dtype=int).tolist(),indices=np.fromstring(next(cursor),sep=' ',dtype=int).tolist(),
             data=np.fromstring(next(cursor),sep=' ').tolist(),idf=np.fromstring(next(cursor),sep=' ').tolist())
  value['indptr']=(np.array(value['indptr'])-1).tolist();value['indices']=(np.array(value['indices'])-1).tolist()
  value['names']=[read_string() for _ in range(names)];assert len(value['idf'])==idf and len(value['data'])==nnz
  value['tokens']=[[read_string() for _ in range(int(next(cursor)))] for _ in range(n)]
  r['native']=value
  for key,wanted in r['source'].items():
   actual=value[key]
   if key in ['data','idf']:passed=np.asarray(actual).shape==np.asarray(wanted).shape and np.allclose(actual,wanted,atol=3e-13,rtol=3e-13,equal_nan=True)
   else:passed=actual==wanted
   if not passed:r['differences'].append(key)
 assert next(cursor,None) is None


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args();root=Path(__file__).resolve().parents[1]
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
 files=[Path(__file__),a.executable,root/'app/reference_text_callbacks_driver.f90',root/'src/sklearn_hashing_text.f90',root/'src/sklearn_feature_extraction_text.f90',Path(text_source.__file__)]
 frozen={str(p.resolve()):sha(p) for p in files};records=[];accepted=[];rejected=[]
 for c in configurations():
  with warnings.catch_warnings():
   warnings.simplefilter('ignore');error=None
   try:expected=oracle(c)
   except ValueError as e:expected=None;error=type(e).__name__+': '+str(e)
  r=dict(config=c,source=expected,source_error=error,differences=[]);records.append(r);(accepted if expected is not None else rejected).append(r)
 a.report.with_name(a.report.stem+'_oracles.json').write_text(json.dumps(dict(records=records),ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 with tempfile.TemporaryDirectory(prefix='fsklearn-text-callback-inputs-') as directory:
  inp=Path(directory)/'input.txt';out=Path(directory)/'output.txt';inp.write_text(str(len(accepted))+'\n'+''.join(encode(r['config']) for r in accepted))
  p=subprocess.run([str(a.executable.resolve()),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
  if p.returncode:a.report.with_name(a.report.stem+'_failure.json').write_text(json.dumps(dict(stdout=p.stdout,stderr=p.stderr),indent=2)+'\n')
  assert p.returncode==0,(p.stdout,p.stderr);parse(out.read_text().splitlines(),accepted)
  for r in rejected:
   inp.write_text('1\n'+encode(r['config']));p=subprocess.run([str(a.executable.resolve()),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
   r.update(native_returncode=p.returncode,stdout=p.stdout,stderr=p.stderr)
   if not(p.returncode and 'fscikit-learn:' in p.stdout and not any(t in p.stderr for t in ['SIGFPE','SIGSEGV','Fortran runtime error'])):r['differences'].append('rejection')
 assert frozen=={p:sha(p) for p in frozen}
 failures=[i for i,r in enumerate(records) if r['differences']]
 a.report.write_text(json.dumps(dict(configurations=len(records),accepted=len(accepted),rejected=len(rejected),failures=failures,records=records,
  inputs_sha256=frozen,versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__),rtol=3e-13,atol=3e-13),ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print('Text callbacks:',len(records),'configurations;',len(accepted),'accepted;',len(rejected),'rejected; failures',failures[:40],flush=True);raise SystemExit(bool(failures))


if __name__=='__main__':main()
