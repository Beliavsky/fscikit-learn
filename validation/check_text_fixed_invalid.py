"""Fixed vocabulary validation and inverse/fitted-state source rejections."""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer,TfidfVectorizer

def source(case):
    vocabulary=['red']
    if case=='empty_vocab':vocabulary=[]
    if case=='duplicate':vocabulary=['red','red']
    if case=='repeated_index':vocabulary={'red':0,'fox':0}
    if case=='index_gap':vocabulary={'red':0,'fox':2}
    if case=='index_negative':vocabulary={'red':0,'fox':-1}
    if case in ['empty_vocab','duplicate','repeated_index','index_gap','index_negative']:
        return CountVectorizer(vocabulary=vocabulary).get_feature_names_out()
    if case=='inverse_unfitted':return CountVectorizer().inverse_transform([[1.]])
    if case=='tfidf_prefit':return TfidfVectorizer(vocabulary=vocabulary).transform(['red'])
    if case=='tfidf_empty':return TfidfVectorizer(vocabulary=vocabulary).fit_transform([])
    model=CountVectorizer(vocabulary=vocabulary)
    x=np.ones((1,1))
    if case=='inverse_rows':x=np.empty((0,1))
    if case=='inverse_cols':x=np.empty((1,0))
    if case=='inverse_nan':x=csr_matrix([[np.nan]])
    if case=='inverse_index':x=np.array([[0.,1.]])
    return model.inverse_transform(x)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);args=ap.parse_args();cases=[]
    messages={'empty_vocab':'empty fixed text vocabulary','duplicate':'duplicate term',
        'repeated_index':'repeated indices','index_gap':'zero-based range','index_negative':'zero-based range',
        'index_length':'term/index lengths differ','term_storage':'unallocated',
        'inverse_unfitted':'count vectorizer is not fitted','inverse_rows':'nonempty','inverse_cols':'nonempty',
        'inverse_nan':'inverse text matrix must be finite','inverse_index':'feature index exceeds vocabulary',
        'inverse_storage':'CSR arrays are unallocated','tfidf_prefit':'TF-IDF transformer is not fitted',
        'tfidf_empty':'TF-IDF count matrix must be nonempty'}
    native={'index_length','term_storage','inverse_storage'}
    for name,message in messages.items():
        error=None
        if name not in native:
            try:source(name)
            except (ValueError,IndexError,AttributeError) as e:error=str(e)
            else:raise AssertionError((name,'Source accepted'))
        run=subprocess.run([str(args.executable.resolve()),name],capture_output=True,text=True)
        assert run.returncode!=0 and message in run.stdout+run.stderr,(name,run.stdout,run.stderr)
        assert 'above upper bound' not in run.stderr and 'Segmentation fault' not in run.stderr
        cases.append(dict(case=name,source_error=error,oracle='source_failure' if error else 'native_binding_guard',passed=True))
    args.report.write_text(json.dumps(dict(verification_complete=True,cases=cases),indent=2)+'\n')
    print(len(cases),'fixed/inverse text guards passed',flush=True)

if __name__=='__main__':main()
