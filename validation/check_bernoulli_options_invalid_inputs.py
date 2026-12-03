import argparse,subprocess
import numpy as np
from sklearn.naive_bayes import BernoulliNB
ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True);args=ap.parse_args()
for case in range(1,21):
    p=subprocess.run([args.executable,str(case)],text=True,capture_output=True)
    if case==18:
        source=BernoulliNB(binarize=None).partial_fit(np.array([[-.5],[.2],[.7]]),[-7,4,4],classes=[-7])
        assert p.returncode==0 and 'accepted unknown labels in one-class encoding' in p.stdout
        rows=p.stdout.splitlines()
        np.testing.assert_allclose(np.fromstring(rows[0],sep=' '),source.class_count_,rtol=3e-10,atol=3e-10)
        np.testing.assert_allclose(np.fromstring(rows[1],sep=' '),source.feature_count_.ravel(),rtol=3e-10,atol=3e-10)
        continue
    assert p.returncode and 'ERROR STOP'in p.stderr and 'SIGFPE'not in p.stderr,(case,p.stdout,p.stderr)
print('20 Bernoulli option input guards passed')
