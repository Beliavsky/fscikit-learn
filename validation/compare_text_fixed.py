"""Fixed list/mapping vocabulary and ragged inverse terms vs sklearn 1.6.1."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import warnings
import numpy as np
from scipy.sparse import csr_matrix,issparse
from sklearn.feature_extraction.text import CountVectorizer,TfidfVectorizer
import sklearn

sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
VOCABS=[['red','fox','blue','missing'],['fox','RED','red fox','blue',''],['a','a ',' ','\0','red'],
        ['x'*513,'x'*514,'red',''],['caf\u00e9','\u9752','fox','red'],['word0003','word0001','word0002','word0000'],['']]
DOCS=['red fox red blue','blue fox jumps RED','a a\0 red','x'*513+' word0001 word0003']
QUERY=['red fox missing','blue a ','','x'*514]
RESET=['fresh learned red fox','new blue fox']

def fixtures():
    for index,(kind,which,analyzer,mapped,binary,lower,mode) in enumerate(itertools.product(
            [0,1],range(len(VOCABS)),['word','char','char_wb'],[0,1],[False,True],[False,True],[0,1])):
        terms=VOCABS[which].copy()
        if which==2 and mode:terms[1]='a \t' # avoid a duplicate after deliberate character-pad trimming
        yield dict(kind=kind,which=which,analyzer=analyzer,mapped=mapped,binary=binary,lower=lower,mode=mode,
            norm=index%3,idf=(index//3)%2,smooth=(index//5)%2,stop=(index//7)%3,learned=0),terms,DOCS,QUERY
    for kind,analyzer,mode in itertools.product([0,1],['word','char','char_wb'],[0,1]):
        yield dict(kind=kind,analyzer=analyzer,mapped=0,binary=False,lower=True,mode=mode,norm=2,idf=1,
            smooth=1,stop=0,learned=1),[],DOCS,QUERY
    for analyzer,mapped,mode in itertools.product(['word','char','char_wb'],[0,1],[0,1]):
        yield dict(kind=0,analyzer=analyzer,mapped=mapped,binary=False,lower=True,mode=mode,norm=0,idf=0,
            smooth=1,stop=0,learned=0,case='empty_fixed_fit'),VOCABS[0],[],QUERY

def kwargs(c,vocab):
    return dict(analyzer=c['analyzer'],ngram_range=(1,2) if c['analyzer']=='word' else (1,3),
        lowercase=c['lower'],binary=c['binary'],vocabulary=vocab,dtype=np.float64,
        stop_words=None if c['stop']==0 else 'english' if c['stop']==1 else ['red'],
        min_df=1 if c['learned'] else 10,max_df=1. if c['learned'] else 1,
        max_features=None if c['learned'] else 1)

def raw_matrix(n):
    first=min(1,n-1)
    return csr_matrix(([1.,-1.,0.,2.,0.,-3.,4.],[first,first,n+1,0,n,n-1,0],[0,4,7]),shape=(2,n+2))

def payload(c,terms,docs,query,raw):
    grams=(1,2) if c['analyzer']=='word' else (1,3)
    lines=[' '.join(map(str,[len(docs),len(query),c['kind'],['word','char','char_wb'].index(c['analyzer']),
        *grams,int(c['lower']),int(c['binary']),len(terms),c['mapped'],c['mode'],c['norm'],c['idf'],c['smooth'],c['stop'],c['learned']]))]
    for text in terms:
        data=text.encode('utf-8');lines += [str(len(data)),data.hex()]
    if c['mapped']:lines.append(' '.join(map(str,reversed(range(len(terms))))))
    for text in list(docs)+list(query):
        data=text.encode('ascii');lines += [str(len(data)),data.hex()]
    lines += [' '.join(map(str,[*raw.shape,raw.nnz])),' '.join(map(str,raw.indptr+1)),
        ' '.join(map(str,raw.indices+1)),' '.join(format(v,'.17g') for v in raw.data)]
    return '\n'.join(lines)+'\n'

def parse(output):
    lines=iter(output.splitlines());fields={}
    def text():
        n=int(next(lines));value=bytes.fromhex(next(lines).strip());assert len(value)==n;return value
    for line in lines:
        header=line.split();name=header[0]
        if name in ['prefit_names','names','cleared_names']:fields[name]=[text() for _ in range(int(header[1]))]
        elif name in ['fixed','cleared_fixed']:fields[name]=int(header[1])
        elif name.startswith('inverse'):
            fields[name]=[[text() for _ in range(int(next(lines)))] for _ in range(int(header[1]))]
        elif name in ['prefit_query','fit','query']:
            n,p,nnz=map(int,header[1:]);ptr=np.fromstring(next(lines),sep=' ',dtype=int)
            cols=np.fromstring(next(lines),sep=' ',dtype=int);data=np.fromstring(next(lines),sep=' ')
            assert len(cols)==len(data)==nnz;fields[name]=csr_matrix((data,cols,ptr),shape=(n,p))
        else:
            assert name in ['dense_query','idf'];n,p=map(int,header[1:]);fields[name]=np.fromstring(next(lines),sep=' ').reshape(n,p,order='F')
    return fields

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);ap.add_argument('--profile',required=True);args=ap.parse_args()
    exe=args.executable.resolve();digest=sha(exe);configs=[];checks=[];rejections=[];source_warnings=[];values=byte_count=0;max_error=0.
    for index,(c,terms,docs,query) in enumerate(fixtures()):
        if c['mode']:
            terms=[t.rstrip(' ') for t in terms];docs=[t.rstrip(' ') for t in docs];query=[t.rstrip(' ') for t in query]
        vocab=None if c['learned'] else {t:i for t,i in zip(terms,reversed(range(len(terms))))} if c['mapped'] else terms
        options=kwargs(c,vocab);cls=TfidfVectorizer if c['kind'] else CountVectorizer
        if c['kind']:options.update(norm=[None,'l1','l2'][c['norm']],use_idf=bool(c['idf']),smooth_idf=bool(c['smooth']))
        source=cls(**options);wanted={};source_error=None;stage='setup';raw=raw_matrix(max(2,len(terms)))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                if not c['learned']:
                    stage='prefit_names';wanted['prefit_names']=[t.encode('utf-8') for t in source.get_feature_names_out()]
                    if not c['kind']:stage='prefit_query';wanted['prefit_query']=source.transform(query)
                stage='fit';wanted['fit']=source.fit_transform(docs)
                wanted['names']=[t.encode('utf-8') for t in source.get_feature_names_out()]
                wanted['fixed']=int(source.fixed_vocabulary_);raw=raw_matrix(len(wanted['names']))
                stage='query';wanted['query']=source.transform(query);wanted['dense_query']=wanted['query'].toarray()
                for key,matrix in [('inverse_query',wanted['query']),('inverse_dense_query',wanted['dense_query']),
                                   ('inverse_raw',raw),('inverse_raw_dense',raw.toarray())]:
                    stage=key;wanted[key]=[[t.encode('utf-8') for t in row] for row in source.inverse_transform(matrix)]
                wanted['idf']=source.idf_.reshape(1,-1) if c['kind'] and c['idf'] else np.empty((1,0))
                reset_options=dict(options,vocabulary=None,min_df=1,max_df=1.,max_features=None)
                stage='clear';reset=cls(**reset_options).fit(RESET)
                wanted['cleared_names']=[t.encode('utf-8') for t in reset.get_feature_names_out()];wanted['cleared_fixed']=int(reset.fixed_vocabulary_)
            except (ValueError,IndexError) as e:source_error=str(e)
        if caught:source_warnings.append(dict(fixture=index,messages=[str(w.message) for w in caught]))
        run=subprocess.run([str(exe)],input=payload(c,terms,docs,query,raw),capture_output=True,text=True)
        if source_error:
            assert run.returncode!=0 and 'fscikit-learn:' in run.stdout+run.stderr,(index,c,stage,source_error,run.stdout,run.stderr)
            rejections.append(dict(fixture=index,stage=stage,error=source_error,passed=True));checks.append(dict(fixture=index,field='source_rejection',passed=True))
        else:
            assert run.returncode==0,(index,c,run.stdout,run.stderr);actual=parse(run.stdout);assert actual.keys()==wanted.keys()
            for key,want in wanted.items():
                got=actual[key]
                if isinstance(want,list):
                    assert got==want,(index,c,key,got,want)
                    byte_count+=sum(len(t) for row in want for t in row) if key.startswith('inverse') else sum(map(len,want))
                    checks.append(dict(fixture=index,field=key+'_bytes',passed=True))
                elif isinstance(want,int):assert got==want;checks.append(dict(fixture=index,field=key,passed=True))
                else:
                    assert got.shape==want.shape
                    parts=[('indptr',got.indptr,want.indptr),('indices',got.indices,want.indices),('data',got.data,want.data)] if issparse(want) else [('dense',got,want)]
                    for name,a,b in parts:
                        if name in ['indptr','indices'] or not c['kind']:np.testing.assert_array_equal(a,b,err_msg=str((index,c,key,name)))
                        else:np.testing.assert_allclose(a,b,atol=3.e-14,rtol=3.e-14,equal_nan=True,err_msg=str((index,c,key)))
                        finite=np.isfinite(a)&np.isfinite(b)
                        if np.any(finite):max_error=max(max_error,float(np.max(abs(a[finite]-b[finite]))))
                        values+=a.size;checks.append(dict(fixture=index,field=key+'_'+name,passed=True))
        configs.append(c)
        if (index+1)%100==0:print(index+1,'fixed/inverse text fixtures passed',flush=True)
    assert sha(exe)==digest;root=Path(sklearn.__file__).parent
    args.report.write_text(json.dumps(dict(verification_complete=True,profile=args.profile,fixtures=len(configs),
        comparison_groups=len(checks),compared_values=values,exact_text_bytes=byte_count,max_absolute_error=max_error,
        configurations=configs,checks=checks,source_rejections=rejections,source_warnings=source_warnings,
        count_dtype_adapter='real64; Source dtype=float64',executable_sha256=digest,validator_sha256=sha(__file__),
        source_sha256={'feature_extraction/text.py':sha(root/'feature_extraction/text.py')}),indent=2)+'\n')
    print(len(configs),'fixtures /',len(checks),'fixed/inverse text groups passed',flush=True)

if __name__=='__main__':main()
