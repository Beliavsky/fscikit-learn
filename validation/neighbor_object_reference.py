"""Pinned sklearn DistanceMetric object factories for neighbor reference grids."""
import re
import numpy as np
from sklearn.metrics import DistanceMetric
METRICS=['euclidean','manhattan','chebyshev','minkowski','haversine','braycurtis','canberra','hamming',
 'dice','jaccard','rogerstanimoto','russellrao','sokalmichener','sokalsneath','matching','kulsinski',
 'seuclidean','mahalanobis','pyfunc','asymmetric','negative']
def callback_l1(a,b):return float(np.sum(np.abs(a-b)))
def callback_asymmetric(a,b):return float(a[0]+2*b[0])
def callback_negative(a,b):return -2.
def metric(name,features,power=2.):
 variance=1.+.25*np.arange(1,features+1);weights=.25+.5*np.arange(1,features+1)
 precision=np.diag(1./variance)
 if features>1:precision[0,1]=precision[1,0]=.05
 if name=='seuclidean':return DistanceMetric.get_metric(name,V=variance)
 if name=='mahalanobis':return DistanceMetric.get_metric(name,VI=precision)
 if name=='minkowski':return DistanceMetric.get_metric(name,p=power,w=weights)
 if name=='pyfunc':return DistanceMetric.get_metric('pyfunc',func=callback_l1)
 if name=='asymmetric':return DistanceMetric.get_metric('pyfunc',func=callback_asymmetric)
 if name=='negative':return DistanceMetric.get_metric('pyfunc',func=callback_negative)
 return DistanceMetric.get_metric(name)
def error_text(error):
 return re.sub(r'0x[0-9a-fA-F]+','0x<address>',type(error).__name__+': '+str(error))
