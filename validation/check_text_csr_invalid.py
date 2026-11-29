"""Learned text/TF-IDF source failures and native byte/storage/capacity guards."""
import argparse
import json
from pathlib import Path
import subprocess
import warnings
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer,TfidfTransformer

def source(case):
    docs=['red fox'];count=CountVectorizer()
    if case=='unfitted':return count.transform(docs)
    if case=='empty':docs=['a I z']
    if case=='min_zero':count.min_df=0
    if case=='min_fraction':count.min_df=1.1
    if case=='min_nan':count.min_df=np.nan
    if case=='df_conflict':count.min_df=2;count.max_df=1;docs+=['blue dog']
    if case=='features':count.max_features=-1
    if case=='analyzer':count.analyzer='bad'
    if case=='grams':count.ngram_range=(3,1)
    tf=TfidfTransformer();x=np.array([[1.]])
    if case=='idf_unfitted':return tf.transform(x)
    if case=='idf_norm':tf.norm='bad';return tf.fit(x)
    if case=='idf_width':tf.fit(np.array([[1.,2.]]));return tf.transform(x)
    if case=='idf_finite':return tf.fit(np.array([[np.nan]]))
    if case=='idf_zero':return TfidfTransformer(sublinear_tf=True).fit_transform(csr_matrix(([0.],[0],[0,1]),shape=(1,1)))
    return count.fit(docs)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);args=ap.parse_args();cases=[]
    messages={'unfitted':'count vectorizer is not fitted','empty':'empty text vocabulary',
        'min_zero':'integer min_df must be positive','min_fraction':'invalid fractional min_df','min_nan':'min_df must be finite',
        'df_conflict':'max_df corresponds to fewer','features':'max_features must be nonnegative','analyzer':'unknown analyzer',
        'grams':'invalid ngram range','idf_unfitted':'TF-IDF transformer is not fitted','idf_norm':'unsupported TF-IDF norm',
        'idf_width':'TF-IDF feature count mismatch','idf_finite':'X contains NaN or infinity','idf_zero':'normalization requires finite',
        'idf_storage':'CSR arrays are unallocated','unallocated':'document is unallocated',
        'ascii':'requires ASCII text','capacity':'text dense result exceeds native range'}
    native={'idf_storage','unallocated','ascii','capacity'}
    for name,message in messages.items():
        error=None
        if name not in native:
            try:
                with warnings.catch_warnings():warnings.simplefilter('ignore');source(name)
            except ValueError as e:error=str(e)
            else:raise AssertionError((name,'Source accepted'))
        run=subprocess.run([str(args.executable.resolve()),name],capture_output=True,text=True)
        assert run.returncode!=0 and message in run.stdout+run.stderr,(name,run.stdout,run.stderr)
        assert 'above upper bound' not in run.stderr and 'Segmentation fault' not in run.stderr
        cases.append(dict(case=name,oracle='source_failure' if error else 'native_binding_guard',source_error=error,passed=True))
    args.report.write_text(json.dumps(dict(verification_complete=True,cases=cases),indent=2)+'\n')
    print(len(cases),'text/TF-IDF rejection guards passed',flush=True)

if __name__=='__main__':main()
