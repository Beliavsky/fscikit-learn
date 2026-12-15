"""Relink current graph unit for diagnosis; final fpm validation remains required."""
from pathlib import Path
import json,os,subprocess,sys
import build_neighbor_graph_metrics as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT
p=json.loads((OUT/'package_report.json').read_bytes());work=Path(p['workspace']);folder=work/'probe';folder.mkdir(exist_ok=True)
mods=sorted({v.parent for v in (work/'consumer/build').rglob('*.mod')});archives=sorted((work/'consumer/build').rglob('*.a'));assert archives
flags=['-ffree-line-length-none','-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow','-J'+str(folder),'-I'+str(folder),*['-I'+str(v) for v in mods]]
env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',GFORTRAN_ERROR_BACKTRACE='0')
inputs=[ROOT/'src/sklearn_neighbor_sparse_query.f90',ROOT/'src/sklearn_neighbor_query.f90',ROOT/'src/sklearn_neighbor_graph.f90',ROOT/'test/test_neighbor_graph_metrics.f90',ROOT/'app/reference_neighbor_graph_metrics.f90',Path(__file__),ROOT/'validation/compare_neighbor_graph_metrics.py']
frozen={str(v):cfg.sha(v) for v in inputs}
def run(args,label):
 with (OUT/('probe_'+label+'.log')).open('w') as log:r=subprocess.run(list(map(str,args)),cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
 assert r.returncode==0,(label,(OUT/('probe_'+label+'.log')).read_text(errors='replace')[-3000:])
sparse=folder/'sklearn_neighbor_sparse_query.o';run([cfg.FC,*flags,'-c',ROOT/'src/sklearn_neighbor_sparse_query.f90','-o',sparse],'sparse_compile')
query=folder/'sklearn_neighbor_query.o';run([cfg.FC,*flags,'-c',ROOT/'src/sklearn_neighbor_query.f90','-o',query],'query_compile')
obj=folder/'sklearn_neighbor_graph.o';run([cfg.FC,*flags,'-c',ROOT/'src/sklearn_neighbor_graph.f90','-o',obj],'compile')
for name,subdir in [('test_neighbor_graph_metrics','test'),('reference_neighbor_graph_metrics','app')]:
 exe=folder/(name+'.exe');run([cfg.FC,*flags,ROOT/subdir/(name+'.f90'),obj,query,sparse,*archives,work/'windows_locale_copy.o','-static-libgfortran','-Wl,--wrap=setlocale','-Wl,--strip-debug','-o',exe],name+'_link')
 if subdir=='test':run([exe],name)
 else:run([sys.executable,ROOT/'validation/compare_neighbor_graph_metrics.py','--executable',exe,'--report',OUT/'probe_smoke.json','--smoke'],'smoke')
assert all(cfg.sha(path)==h for path,h in frozen.items())
print('Graph diagnostic native regression and smoke grid passed')
