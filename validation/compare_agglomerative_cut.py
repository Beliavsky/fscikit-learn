"""Exact full-heap / partial-root labels and pooled columns against sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
import sklearn
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import AgglomerativeClustering,FeatureAgglomeration
from sklearn.cluster._agglomerative import _hc_cut
from sklearn.cluster._hierarchical_fast import hc_get_heads
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
METHODS=['complete','average','ward','single']

def fixtures():
 for seed,n,p in [(0,2,3),(7,7,5),(42,17,4),(2026,33,7)]:
  r=np.random.RandomState(471+seed)
  for kind in range(3):
   x=r.normal(size=(n,p))
   if kind==1:x=r.randint(-3,4,size=(n,p)).astype(float)
   if kind==2:x[:]=0
   for method,mode,full,feature in itertools.product(range(4),[0,1,2,3,4,5],range(3),range(2)):
    # Deterministic varied cuts include both ends and actual partial forests.
    requested=[1,2,n,max(1,n//2)][(method+mode+full+feature+kind)%4]
    g=np.eye(n)
    for i in range(n-1):g[i,i+1]=1;g[i+1,i]=1
    if mode==2 and n>2:g[n//2-1,n//2]=g[n//2,n//2-1]=0
    yield dict(seed=seed,n=n,p=p,kind=kind,method=method,mode=mode,full=full,feature=feature,clusters=requested,threshold=-1.,pool=(method+mode)%3,x=x,g=g)
   # Threshold equality and adjacent values come solely from a Source full tree.
   for method in range(4):
    tree=AgglomerativeClustering(n_clusters=1,linkage=METHODS[method],compute_distances=True).fit(x)
    height=tree.distances_[len(tree.distances_)//2]
    for threshold in [0.,float(height),float(np.nextafter(height,np.inf))]:
     for feature in range(2):
      yield dict(seed=seed,n=n,p=p,kind=kind,method=method,mode=0,full=1,feature=feature,clusters=0,threshold=threshold,pool=0,x=x,g=np.eye(n))

def connectivity(c):
 g=c['g'];mode=c['mode']
 if mode==0:return None
 if mode==2:return g!=0
 if mode in [3,5]:
  if mode==3:return csr_matrix(g)
  n=c['n'];return csr_matrix((g.ravel(),np.tile(np.arange(n),n),np.arange(n+1)*n),shape=(n,n))
 if mode==4:
  values=[];cols=[];ptr=[0]
  for row in g:
   for j in range(len(row)-1,-1,-1):
    if row[j]:values.extend([.4*row[j],.6*row[j]]);cols.extend([j,j])
   ptr.append(len(values))
  return csr_matrix((values,cols,ptr),shape=g.shape)
 return g

def request(c):
 mode=c['mode'];g=c['g']
 # Driver mode 2 is a logical mask; use mode 1 for the split dense graph above.
 lines=[f"{c['n']} {c['p']} {mode} {c['clusters']} {c['full']} 1 {c['threshold']:.17g} {c['feature']} {c['pool']} {c['method']+1} 1"]
 lines+=[' '.join(format(v,'.17g')for v in row)for row in c['x']]
 if mode:lines+=[' '.join(format(v,'.17g')for v in row)for row in g]
 return '\n'.join(lines)+'\n'

def oracle(c):
 options=dict(n_clusters=c['clusters']or None,linkage=METHODS[c['method']],connectivity=connectivity(c),compute_full_tree=['auto',True,False][c['full']],compute_distances=True,distance_threshold=c['threshold']if c['threshold']>=0 else None)
 cls=AgglomerativeClustering
 if c['feature']:cls=FeatureAgglomeration;options['pooling_func']=[np.mean,np.median,np.max][c['pool']]
 full=c['mode']==0 or c['full']==1 or(c['full']==0 and(c['threshold']>=0 or c['clusters']<max(100,.02*c['n'])))
 with warnings.catch_warnings(record=True)as notes:
  warnings.simplefilter('always')
  try:model=cls(**options).fit(c['x'].T if c['feature']else c['x'])
  except IndexError as error:
   assert not full and c['clusters']==c['n'],(c,error)
   comp=connected_components(csr_matrix(c['g']+c['g'].T),directed=False)[0]
   corrected=dict(meta=[c['n'],c['n'],c['n']if c['feature']else c['p'],comp,0,0,int(comp>1)],labels=list(range(c['n'])),children=[],distances=[],warnings=len(notes),source_correction=dict(kind=type(error).__name__,message=str(error),reason='zero-merge partial tree shape'))
   if c['feature']:corrected.update(pooled=c['x'].T.ravel(order='F').tolist(),inverse=c['x'].T.ravel(order='F').tolist())
   return corrected
 expected=dict(meta=[model.n_clusters_,model.n_leaves_,model.n_features_in_,model.n_connected_components_,len(model.children_),int(full),int(model.n_connected_components_>1)],labels=model.labels_.tolist(),children=model.children_.tolist(),distances=model.distances_.tolist(),warnings=len(notes))
 if c['feature']:
  z=model.transform(c['x'].T);expected.update(pooled=z.ravel(order='F').tolist(),inverse=model.inverse_transform(z).ravel(order='F').tolist())
 return expected

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args();assert sklearn.__version__=='1.6.1'
 cases=list(fixtures());expected=[];requests=[request(c)for c in cases]
 for i,c in enumerate(cases):
  expected.append(oracle(c))
  if(i+1)%500==0:print('Source agglomerative cuts',i+1,flush=True)
 records=[];output_hash=hashlib.sha256()
 for start in range(0,len(cases),32):
  batch=cases[start:start+32]
  with tempfile.TemporaryFile(mode='w+',encoding='utf-8')as output:
   p=subprocess.run([args.executable],input=''.join(requests[start:start+32]),text=True,stdout=output,stderr=subprocess.PIPE);output.seek(0);text=output.read()
  assert p.returncode==0,(start,p.stderr,text[-1500:]);output_hash.update(text.encode());lines=iter(text.splitlines())
  for offset,c in enumerate(batch):
   want=expected[start+offset];header=next(lines).split();meta=list(map(int,header[:5]))+[int(v=='T')for v in header[5:]]
   labels=np.fromstring(next(lines),sep=' ',dtype=int).tolist();children=[list(map(int,next(lines).split()))for _ in range(meta[4])];distance_count=int(next(lines));distances=np.fromstring(next(lines),sep=' ').tolist();assert len(distances)==distance_count
   actual=dict(meta=meta,labels=labels,children=children,distances=distances);diff=[]
   if c['feature']:
    actual['pooled']=np.fromstring(next(lines),sep=' ').tolist();actual['inverse']=np.fromstring(next(lines),sep=' ').tolist()
   for key in ['meta','labels','children']:
    if actual[key]!=want[key]:diff.append(key)
   for key in ['distances']+(['pooled','inverse']if c['feature']else[]):
    if len(actual[key])!=len(want[key])or not np.allclose(actual[key],want[key],atol=3e-8,rtol=3e-8):diff.append(key)
   raw=np.asarray(children,dtype=int).reshape((-1,2))
   if meta[5]:replayed=_hc_cut(meta[0],raw,c['n'])
   else:
    parents=np.arange(c['n']+len(children),dtype=np.intp)
    # Single linkage returns the full hierarchy even for a partial cut; its
    # parent forest contains only the first n-k merges.
    for i,ch in enumerate(children[:c['n']-meta[0]]):parents[ch]=c['n']+i
    roots=hc_get_heads(parents,copy=False)[:c['n']];replayed=np.searchsorted(np.unique(roots),roots)
   assert np.array_equal(labels,replayed),(c,'Native-tree Source label replay')
   records.append(dict(case={k:v for k,v in c.items()if k not in ['x','g']},native=actual,source=want,differences=diff,source_cut_replay_equal=True))
  assert next(lines,None)is None
 failures=[i for i,r in enumerate(records)if r['differences']]
 result=dict(cases=len(records),failures=failures,source_corrections=[i for i,r in enumerate(records)if r['source'].get('source_correction')],records=records,full_cut_cases=sum(r['native']['meta'][5]for r in records),partial_cut_cases=sum(not r['native']['meta'][5]for r in records),input_sha256=hashlib.sha256(''.join(requests).encode()).hexdigest(),native_output_sha256=output_hash.hexdigest(),executable_sha256=sha(args.executable),validator_sha256=sha(__file__),sklearn=sklearn.__version__)
 args.report.write_text(json.dumps(result,indent=2)+'\n');print('Agglomerative cuts:',len(records),'cases;',len(failures),'strict failures',flush=True);return bool(failures)
if __name__=='__main__':raise SystemExit(main())
