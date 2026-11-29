program test_multilabel_scoring
 use sklearn_common,only:dp,require
 use sklearn_metrics,only:roc_auc_score,average_precision_score,roc_auc_score_raw,average_precision_score_raw, &
   f1_score,mean_squared_error
 use sklearn_scorers,only:named_scorer,get_scorer,get_scorer_names
 use sklearn_multioutput,only:multi_output_classifier,classifier_chain,multi_output_regressor
 use sklearn_multiclass,only:one_vs_rest_classifier
 use sklearn_naive_bayes,only:gaussian_nb
 use sklearn_linear_model,only:linear_regression
 use,intrinsic::ieee_arithmetic,only:ieee_is_nan
 implicit none
 integer::y(12,3),i
 integer,allocatable::p(:,:)
 real(dp)::x(12,2),score(12,3),w(12),target(12,2),value
 real(dp),allocatable::raw(:),prediction(:,:)
 type(named_scorer)::scorer
 type(multi_output_classifier)::independent
 type(classifier_chain)::chain
 type(one_vs_rest_classifier)::ovr
 type(multi_output_regressor)::regressor
 type(gaussian_nb)::base
 type(linear_regression)::linear
 do i=1,12
  x(i,:)=[real(i,dp)/10,sin(real(i,dp))]
  y(i,:)=[mod(i,2),mod(i/2,2),mod(i/3,2)]
 end do
 score=real(y,dp)*.8_dp+.1_dp;w=1;w(:2)=0
 call require(roc_auc_score(y,score)==1,'perfect multilabel ROC AUC')
 call require(average_precision_score(y,score,average='micro')==1,'perfect micro average precision')
 raw=roc_auc_score_raw(y,score)
 call require(size(raw)==3.and.all(raw==1),'per-label ROC AUC')
 raw=average_precision_score_raw(y,score,w)
 call require(size(raw)==3.and.all(raw==1),'weighted per-label AP')
 value=roc_auc_score(0*y,score,average='macro')
 call require(ieee_is_nan(value),'missing label support retains ROC NaN')
 call require(roc_auc_score(0*y,score,average='weighted')==0,'zero aggregate support')
 call independent%fit(x,y,base)
 scorer=get_scorer('f1_samples');p=independent%predict(x)
 call require(abs(scorer%score(independent,x,y,w)-f1_score(y,p,average='samples',sample_weight=w))<1.e-14_dp, &
  'matrix sample scorer uses independent-output predictions')
 call require(abs(scorer%score(independent,x,y==1,w)-scorer%score(independent,x,real(y,dp),w))<1.e-14_dp, &
  'logical and real indicator target bindings')
 call chain%fit(x,y,base);p=chain%predict(x)
 call require(abs(scorer%score(chain,x,y)-f1_score(y,p,average='samples'))<1.e-14_dp,'chain sample scorer')
 call ovr%fit(x,y,base);p=ovr%predict_indicator(x)
 call require(abs(scorer%score(ovr,x,y)-f1_score(y,p,average='samples'))<1.e-14_dp,'OVR sample scorer')
 target(:,1)=1+x(:,1);target(:,2)=x(:,2)
 call regressor%fit(x,target,linear);prediction=regressor%predict(x)
 scorer=get_scorer('neg_mean_squared_error')
 call require(abs(scorer%score(regressor,x,target,w)+mean_squared_error(target,prediction,sample_weight=w))<1.e-14_dp, &
  'matrix regression scorer')
 print *,'multilabel scoring tests passed'
end program
