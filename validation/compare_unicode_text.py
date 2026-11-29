"""Multilingual shared analyzers and three text vectorizers vs sklearn."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import warnings
import numpy as np
from scipy.sparse import issparse
import sklearn
from sklearn.feature_extraction.text import HashingVectorizer,CountVectorizer,TfidfVectorizer
from compare_hashing_vectorizer import encode,parse as parse_hash,reconstruct
from compare_text_csr import parse as parse_text
from unicode_text_sources import property_ranges

sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
CORPORA=[
 ['CAF\u00c9 na\u00efve \u00c5NGSTR\u00d6M Stra\u00dfe \u1e9e','\u00e9cole caf\u00e9 e\u0301cole co\u00f6perate','\u0130 I \u0130T L\u0130MA'],
 ['\u4e2d\u6587\u6d4b\u8bd5 \u6771\u4eac \ud55c\uad6d\uc5b4','\u0627\u0644\u0639\u0631\u0628\u064a\u0629 \u0641\u0627\u0631\u0633\u06cc','\u0939\u093f\u0928\u094d\u0926\u0940 \u09ac\u09be\u0982\u09b2\u09be \u0e20\u0e32\u0e29\u0e32\u0e44\u0e17\u0e22'],
 ['\u039f\u03a3 \u0391\u03a3\u0391 \u03a3 \u0391\u0345\u03a3','\u039f\u03a3\u0301\u0391 \u0391\u03a3\u200b\u0391 \u0391\u03a3\u200b!','\u0391\u039b\u03a6\u0391\u03a3 \u1f08\u0399 \u03a3\u03a3'],
 ['\U00010400\U00010401 \U00010428\U00010429 \U0001d400\U0001d401','\uff21\uff22\uff23 \uff11\uff12\uff13 \u00b2\u2167_\u0661\u0662','\U0001f469\u200d\U0001f4bb \U0001f603\U0001f642 a\u0301\u0308'],
 ['aa\u00a0bb cc\u2009\u2009dd','one\u202ftwo\u3000three\u0085four','x\u200bY \ufeffBOM \x00 nul\ufffe'],
 ['\u0130'*4+' A\u03a3\u0345 \u212a\u212b','\u1e9e\u1e9e \u041c\u041e\u0421\u041a\u0412\u0410 \u10a0\u10a1','a I \u00e9 \u4e2d _ \u00b2'],
]

def fixtures():
    for index,(which,analyzer,lower,minimum,grams) in enumerate(itertools.product(range(len(CORPORA)),range(3),[False,True],[1,2],[(1,1),(1,3)])):
        yield dict(which=which,analyzer=analyzer,lower=lower,minimum=minimum,grams=grams,stop=index%3,
            norm=index%3,sign=bool(index%2),binary=bool((index//3)%2),width=[1,7,1024][(index//5)%3],mode=index%2),CORPORA[which]
    # Context boundaries from every Case_Ignorable range, with Greek sigma.
    contexts=[]
    for lo,hi in property_ranges('Case_Ignorable'):
        for cp in {lo,hi}:contexts.extend(['A\u03a3'+chr(cp)+'A','A\u03a3'+chr(cp)+'!','A'+chr(cp)+'\u03a3'])
    for i in range(0,len(contexts),80):
        yield dict(which='sigma_boundaries',analyzer=0,lower=True,minimum=1,grams=(1,1),stop=0,
            norm=0,sign=True,binary=False,width=1024,mode=0),[' '.join(contexts[i:i+80]),'\u0391\u039b\u03a6\u0391\u03a3','\u0130T']

def text_payload(c,docs,kind):
    custom=['caf\u00e9','\u4e2d\u6587','\u03bf\u03c2'] if c['stop']==2 else []
    head=[len(docs),len(docs),kind,c['analyzer'],*c['grams'],c['minimum'],int(c['lower']),int(c['binary']),
        int(c['stop']==1),len(custom),0,1,0,1.,0,c['norm'],1,1,int(c['binary']),c['mode']]
    lines=[' '.join(map(str,head))]
    for value in custom+docs+docs:
        data=value.encode('utf-8');lines += [str(len(data)),data.hex()]
    return '\n'.join(lines)+'\n'

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--hash-executable',type=Path,required=True)
    ap.add_argument('--text-executable',type=Path,required=True);ap.add_argument('--profile',required=True)
    ap.add_argument('--report',type=Path,required=True);ap.add_argument('--accent-suite',action='store_true');args=ap.parse_args()
    hexe=args.hash_executable.resolve();texe=args.text_executable.resolve();digests={str(p):sha(p) for p in [hexe,texe]}
    checks=[];configs=[];rejects=[];warns=[];exact_bytes=0;values=0;max_error=0.
    if args.accent_suite:
        CORPORA.extend([
            ['\ufdfa \ufb03 \u337f \u2167 \u00bd \u2460','\uac00\uac01 \ud7a3 \u1100\u1161\u11a8','\uff21\uff22\uff23 \U0001d400\U0001d401 \ufb00'],
            ['a\u0315\u0300 \u00c5\u0323 A\u03a3\u0345A','\u034f\ufe0f \u093e\u093f \u20dd','\u00df \u1e9e \u0142 \u00f8 \u0152 \u00c6'],
            ['caf\u00e9 cafe \u0130 I \u212b','\u2126 \u212a \u212b \u00b5 \u017f','a\x00\u00e9 \u00a0 \u3000'],
            ['\u4e2d\u6587 \u0391\u039b\u03a6\u0391','\u0627\u0644\u0639\u0631\u0628\u064a\u0629','\U0001f603 \u0301\u0345 \ufe0f'],
        ])
    cases=list(fixtures())
    if args.accent_suite:cases=[(dict(c,strip=mode),docs) for c,docs in cases for mode in ['none','ascii','unicode']]
    for index,(c,docs) in enumerate(cases):
        if c['mode']:docs=[s.rstrip(' ') for s in docs]
        stop=None if c['stop']==0 else 'english' if c['stop']==1 else ['caf\u00e9','\u4e2d\u6587','\u03bf\u03c2']
        options=dict(analyzer=['word','char','char_wb'][c['analyzer']],ngram_range=c['grams'],
            lowercase=c['lower'],stop_words=stop,strip_accents=None if c.get('strip','none')=='none' else c['strip'],
            token_pattern=rf"(?u)\b\w{{{c['minimum']},}}\b")
        arguments=[] if c.get('strip','none')=='none' else ['accent_'+c['strip']]
        h=HashingVectorizer(**options,n_features=c['width'],alternate_sign=c['sign'],binary=c['binary'],norm=[None,'l1','l2'][c['norm']])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');wanted=h.transform(docs);tokens=[h.build_analyzer()(s) for s in docs]
        if caught:warns.append(dict(fixture=index,kind='hash',messages=[str(w.message) for w in caught]))
        custom=stop if isinstance(stop,list) else []
        header=[len(docs),c['width'],c['analyzer'],*c['grams'],c['minimum'],int(c['lower']),int(c['sign']),int(c['binary']),int(c['stop']==1),c['norm'],c['mode'],len(custom)]
        run=subprocess.run([str(hexe),*arguments],input=' '.join(map(str,header))+'\n'+''.join(encode(s) for s in custom+docs),capture_output=True,text=True)
        assert run.returncode==0,(index,c,run.stdout,run.stderr);got,actual_tokens=parse_hash(run.stdout)
        assert actual_tokens==tokens,(index,c,actual_tokens,tokens);exact_bytes+=sum(len(t.encode('utf-8')) for row in tokens for t in row)
        checks.append(dict(fixture=index,kind='hash',field='tokens',passed=True))
        independent=reconstruct(tokens,c['width'],c['sign'],c['binary'],[None,'l1','l2'][c['norm']])
        for label,reference in [('Source',wanted),('independent_UTF8_hash',independent)]:
            np.testing.assert_array_equal(got.indptr,reference.indptr);np.testing.assert_array_equal(got.indices,reference.indices)
            np.testing.assert_allclose(got.data,reference.data,atol=1.e-15,rtol=2.e-14)
            checks.append(dict(fixture=index,kind='hash',field=label,passed=True));values+=len(got.data)
            max_error=max(max_error,float(np.max(abs(got.data-reference.data),initial=0.)))
        for kind,cls in [(0,CountVectorizer),(1,TfidfVectorizer)]:
            opts=dict(options,dtype=np.float64,binary=c['binary'])
            if kind:opts.update(norm=[None,'l1','l2'][c['norm']],use_idf=True,smooth_idf=True,sublinear_tf=c['binary'])
            model=cls(**opts);error=None
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                try:fit=model.fit_transform(docs);query=model.transform(docs);names=[s.encode('utf-8') for s in model.get_feature_names_out()]
                except ValueError as e:error=str(e)
            if caught:warns.append(dict(fixture=index,kind=kind,messages=[str(w.message) for w in caught]))
            run=subprocess.run([str(texe),*arguments],input=text_payload(c,docs,kind),capture_output=True,text=True)
            if error:
                assert run.returncode!=0 and 'empty text vocabulary' in run.stdout+run.stderr,(index,c,error,run.stdout,run.stderr)
                rejects.append(dict(fixture=index,kind=kind,error=error,passed=True));checks.append(dict(fixture=index,kind=kind,field='source_rejection',passed=True));continue
            assert run.returncode==0,(index,c,kind,run.stdout,run.stderr);actual_names,actual=parse_text(run.stdout)
            assert actual_names==names,(index,c,kind,actual_names,names);exact_bytes+=sum(map(len,names))
            checks.append(dict(fixture=index,kind=kind,field='names',passed=True))
            expected=dict(fit_csr=fit,fit_dense=fit.toarray(),query_csr=query,query_dense=query.toarray(),refit_query=query,
                idf=model.idf_.reshape(1,-1) if kind else np.empty((1,0)))
            for key,reference in expected.items():
                result=actual[key];assert result.shape==reference.shape
                parts=[(result.indptr,reference.indptr),(result.indices,reference.indices),(result.data,reference.data)] if issparse(reference) else [(result,reference)]
                for a,b in parts:
                    if kind:np.testing.assert_allclose(a,b,atol=3.e-14,rtol=3.e-14,err_msg=str((index,c,key)))
                    else:np.testing.assert_array_equal(a,b,err_msg=str((index,c,key)))
                    values+=a.size;max_error=max(max_error,float(np.max(abs(a-b),initial=0.)))
                checks.append(dict(fixture=index,kind=kind,field=key,passed=True))
        configs.append(c)
        if (index+1)%40==0:print(index+1,'Unicode analyzer configurations passed',flush=True)
    assert all(sha(p)==v for p,v in digests.items());root=Path(sklearn.__file__).parent
    args.report.write_text(json.dumps(dict(verification_complete=True,profile=args.profile,configurations=configs,
        fixtures=len(configs)*3,analyzer_configurations=len(configs),comparison_groups=len(checks),checks=checks,
        compared_values=values,exact_text_bytes=exact_bytes,max_absolute_error=max_error,source_rejections=rejects,
        source_warnings=warns,executables_sha256=digests,validator_sha256=sha(__file__),
        source_sha256={'feature_extraction/text.py':sha(root/'feature_extraction/text.py'),'feature_extraction/_stop_words.py':sha(root/'feature_extraction/_stop_words.py')}),indent=2)+'\n')
    print(len(configs)*3,'Unicode model fixtures /',len(checks),'groups: PASS',flush=True)

if __name__=='__main__':main()
