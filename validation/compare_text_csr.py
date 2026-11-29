"""Learned Count/TF-IDF analyzers, exact names, sparse storage and pruning vs sklearn."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import warnings
import numpy as np
from scipy.sparse import csr_matrix,issparse
import sklearn
from sklearn.feature_extraction.text import CountVectorizer,TfidfVectorizer

sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
    docs=['The red fox jumps over the blue fox.','Blue fox, red fox; 17 runners run!',
          ' the GREEN fox and the red dog ','One fox\tjumps\nand two dogs.','xy_12 A a I z -- \x00red red']
    query=['red fox unseen token',' green\tfox ','']
    for index,(kind,analyzer,grams,lower,binary,stop) in enumerate(itertools.product(
            [0,1],['word','char','char_wb'],[(1,1),(1,2),(2,3),(4,5)],[False,True],[False,True],[0,1,2])):
        policy=index%4
        yield dict(kind=kind,analyzer=analyzer,grams=grams,lower=lower,binary=binary,stop=stop,
            min_df=.4 if policy==1 else 1,max_df=3 if policy==2 else 1.,limit=5 if policy==3 else 0,
            norm=index%3,idf=(index//3)%2,smooth=(index//7)%2,sublinear=(index//5)%2,
            mode=index%2,token=1 if index%7==0 else 2,case='analyzers'),docs,query
    for kind,n in itertools.product([0,1],[3,8,17,64,129,257]):
        words=[f'term{i:04d}' for i in range(n)]
        yield dict(kind=kind,analyzer='word',grams=(1,1),lower=True,binary=bool(n%2),stop=0,min_df=0.,
            max_df=1.,limit=max(1,n//2),norm=2,idf=1,smooth=1,sublinear=0,mode=0,token=2,case='ties'),[' '.join(words)]*3,[' '.join(words[::2]),'unknown']
    for kind,analyzer in itertools.product([0,1],['word','char_wb']):
        yield dict(kind=kind,analyzer=analyzer,grams=(1,1) if analyzer=='word' else (300,301),lower=True,
            binary=False,stop=0,min_df=1,max_df=1.,limit=0,norm=0,idf=1,smooth=0,sublinear=1,
            mode=0,token=2,case='long_tokens'),['A'*300,'A'*301,'base '+'z'*600],['A'*300,'z'*601]

def kwargs(c,dtype=np.float64):
    options=dict(analyzer=c['analyzer'],ngram_range=c['grams'],lowercase=c['lower'],binary=c['binary'],
        stop_words=None if c['stop']==0 else 'english' if c['stop']==1 else ['red','the'],
        min_df=c['min_df'],max_df=c['max_df'],max_features=c['limit'] or None,dtype=dtype)
    if c['analyzer']=='word':options['token_pattern']=r'(?u)\b\w{'+str(c['token'])+r',}\b'
    if c['kind']:options.update(norm=[None,'l1','l2'][c['norm']],use_idf=bool(c['idf']),
        smooth_idf=bool(c['smooth']),sublinear_tf=bool(c['sublinear']))
    return options

def payload(c,docs,query):
    stops=['red','the'] if c['stop']==2 else []
    header=[len(docs),len(query),c['kind'],['word','char','char_wb'].index(c['analyzer']),*c['grams'],
        c['token'],int(c['lower']),int(c['binary']),int(c['stop']==1),len(stops),
        int(isinstance(c['min_df'],float)),c['min_df'],int(isinstance(c['max_df'],int)),c['max_df'],c['limit'],
        c['norm'],c['idf'],c['smooth'],c['sublinear'],c['mode']]
    lines=[' '.join(map(str,header))]
    for text in stops+docs+query:
        data=text.encode('ascii');lines += [str(len(data)),data.hex()]
    return '\n'.join(lines)+'\n'

def parse(output):
    lines=iter(output.splitlines());name,count=next(lines).split();assert name=='names';names=[]
    for _ in range(int(count)):
        length=int(next(lines));value=bytes.fromhex(next(lines).strip());assert len(value)==length;names.append(value)
    fields={}
    for key in ['fit_csr','fit_dense','query_csr','query_dense','refit_query','idf']:
        header=next(lines).split();assert header[0]==key
        if 'csr' in key or key=='refit_query':
            n,p,nnz=map(int,header[1:]);ptr=np.fromstring(next(lines),sep=' ',dtype=int)
            cols=np.fromstring(next(lines),sep=' ',dtype=int);data=np.fromstring(next(lines),sep=' ')
            assert len(cols)==len(data)==nnz;fields[key]=csr_matrix((data,cols,ptr),shape=(n,p))
        else:
            n,p=map(int,header[1:]);fields[key]=np.fromstring(next(lines),sep=' ').reshape(n,p,order='F')
    assert next(lines,None) is None
    return names,fields

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);ap.add_argument('--profile',required=True);args=ap.parse_args()
    exe=args.executable.resolve();digest=sha(exe);checks=[];configs=[];rejections=[];source_warnings=[];stock=[];error=0.;values=0;name_bytes=0
    for index,(c,docs,query) in enumerate(fixtures()):
        if c['mode']:docs=[t.rstrip(' ') for t in docs];query=[t.rstrip(' ') for t in query]
        options=kwargs(c);source=(TfidfVectorizer if c['kind'] else CountVectorizer)(**options);source_error=None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                fit=source.fit_transform(docs);test=source.transform(query)
                names=[t.encode('ascii') for t in source.get_feature_names_out()]
                idf=source.idf_.reshape(1,-1) if c['kind'] and c['idf'] else np.empty((1,0))
            except ValueError as e:source_error=str(e)
        if caught:source_warnings.append(dict(fixture=index,messages=[str(w.message) for w in caught]))
        run=subprocess.run([str(exe)],input=payload(c,docs,query),capture_output=True,text=True)
        if source_error:
            assert run.returncode!=0 and 'fscikit-learn:' in run.stdout+run.stderr,(index,c,source_error,run.stdout,run.stderr)
            rejections.append(dict(fixture=index,error=source_error,passed=True));checks.append(dict(fixture=index,field='source_rejection',passed=True))
        else:
            assert run.returncode==0,(index,c,run.stdout,run.stderr)
            actual_names,actual=parse(run.stdout);assert actual_names==names,(index,c,'names',actual_names,names)
            name_bytes+=sum(map(len,names));checks.append(dict(fixture=index,field='names_exact',passed=True))
            wanted=dict(fit_csr=fit,fit_dense=fit.toarray(),query_csr=test,query_dense=test.toarray(),refit_query=test,idf=idf)
            for key,want in wanted.items():
                got=actual[key];assert got.shape==want.shape
                fields=[('indptr',got.indptr,want.indptr),('indices',got.indices,want.indices),('data',got.data,want.data)] if issparse(want) else [('dense',got,want)]
                for field,a,b in fields:
                    if field in ['indptr','indices'] or not c['kind']:np.testing.assert_array_equal(a,b,err_msg=str((index,c,key,field)))
                    else:np.testing.assert_allclose(a,b,atol=3.e-14,rtol=3.e-14,err_msg=str((index,c,key,field)))
                    if a.size:error=max(error,float(np.max(abs(a-b))))
                    values+=a.size;checks.append(dict(fixture=index,field=key+'_'+field,passed=True))
            if not c['kind']:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore');other=CountVectorizer(**kwargs(c,np.int64)).fit(docs)
                stock.append(dict(fixture=index,default_int64_names_match=other.get_feature_names_out().tolist()==source.get_feature_names_out().tolist()))
        configs.append(c)
        if (index+1)%100==0:print(index+1,'learned text fixtures passed',flush=True)
    assert sha(exe)==digest;root=Path(sklearn.__file__).parent
    args.report.write_text(json.dumps(dict(verification_complete=True,profile=args.profile,fixtures=len(configs),
        comparison_groups=len(checks),compared_values=values,name_bytes=name_bytes,max_absolute_error=error,
        configurations=configs,checks=checks,source_rejections=rejections,source_warnings=source_warnings,
        count_dtype_adapter='real64; Source dtype=float64',stock_dtype_observations=stock,
        executable_sha256=digest,validator_sha256=sha(__file__),source_sha256={'feature_extraction/text.py':sha(root/'feature_extraction/text.py')}),indent=2)+'\n')
    print(len(configs),'fixtures /',len(checks),'learned text groups passed',flush=True)

if __name__=='__main__':main()
