program test_matrix_responses
 use sklearn_common,only:dp,require
 use sklearn_metrics,only:roc_auc_score,average_precision_score,average_precision_score_raw,log_loss
 use sklearn_scorers,only:named_scorer,get_scorer
 use sklearn_multioutput,only:multi_output_classifier,classifier_chain,multioutput_probability
 use sklearn_multiclass,only:one_vs_rest_classifier
 use sklearn_naive_bayes,only:gaussian_nb
 use sklearn_sgd,only:sgd_classifier
 use,intrinsic::ieee_arithmetic,only:ieee_is_nan,ieee_value,ieee_quiet_nan
 implicit none
 type(multi_output_classifier)::independent
 type(classifier_chain)::chain
 type(one_vs_rest_classifier)::ovr
 type(gaussian_nb)::base
 type(sgd_classifier)::sgd
 type(named_scorer)::scorer
 type(multioutput_probability),allocatable::prob(:)
 integer::y(16,3),i,j
 real(dp)::x(16,2),p(16,3),w(16),value
 real(dp),allocatable::response(:,:)
 integer::column_y(4,2)
 real(dp)::column_p(4,1),bad_weights(2)
 integer::mc_y(6)
 real(dp)::mc_p(6,3)
 do i=1,16
  x(i,:)=[real(i,dp)/10,sin(real(i,dp))]
  y(i,:)=[mod(i,2),mod(i/2,2),mod(i/3,2)]
 end do
 w=1;w(:2)=0
 call independent%fit(x,y,base);prob=independent%predict_proba(x)
 do j=1,3
  p(:,j)=prob(j)%values(:,2)
 end do
 scorer=get_scorer('roc_auc')
 call require(abs(scorer%score(independent,x,y,w)-roc_auc_score(y,p,sample_weight=w))<1.e-14_dp, &
  'probability-list compression for independent outputs')
 scorer=get_scorer('roc_auc_ovo_weighted')
 call require(abs(scorer%score(independent,x,y,w)-roc_auc_score(y,p,average='weighted',sample_weight=w))<1.e-14_dp, &
  'named ovo on multilabel targets uses weighted binary averaging and accepts weights')
 scorer=get_scorer('neg_log_loss')
 call require(abs(scorer%score(independent,x,y)+log_loss(y,p))<1.e-14_dp,'multilabel log loss response matrix')
 call ovr%fit(x,y(:,:2),base);response=ovr%predict_proba(x)
 value=scorer%score(ovr,x,y(:,:2))
 call require(abs(value+log_loss(y(:,:2),response(:,2)))<1.e-14_dp,'binary-metadata OVR probability compression')
 sgd%loss='log_loss';sgd%max_iter=12;sgd%tol=0;sgd%random_state=42
 call chain%fit(x,y,sgd);response=chain%decision_function(x)
 scorer=get_scorer('average_precision')
 call require(abs(scorer%score(chain,x,y)-average_precision_score(y,response))<1.e-14_dp, &
  'classifier-chain decision preference for AP')
 column_y(:,1)=[0,1,0,1];column_y(:,2)=1-column_y(:,1)
 column_p(:,1)=[.1_dp,.2_dp,.3_dp,.4_dp]
 call require(roc_auc_score(column_y,column_p)==.75_dp,'macro ranking uses response-column count')
 call require(abs(average_precision_score(column_y,column_p)-5._dp/6)<1.e-14_dp, &
  'AP accepts fewer score columns than indicator columns')
 call require(ieee_is_nan(roc_auc_score(0*column_y,column_p,average='micro')), &
  'constant micro ROC returns NaN before checking flattened score length')
 bad_weights=ieee_value(0._dp,ieee_quiet_nan)
 call require(ieee_is_nan(roc_auc_score([0,0],[.1_dp,.2_dp],sample_weight=bad_weights)), &
  'constant binary ROC returns NaN before inspecting weights')
 mc_y=[-7,2,9,-7,2,9];mc_p=.1_dp
 do i=1,6
  mc_p(i,mod(i-1,3)+1)=.8_dp
 end do
 call require(average_precision_score(mc_y,mc_p)==1,'multiclass vector-label average precision')
 call require(average_precision_score(reshape(mc_y,[6,1]),mc_p)==1,'multiclass column-label AP')
 call require(all(average_precision_score_raw(mc_y,mc_p)==1),'multiclass per-class AP')
 call require(roc_auc_score(reshape(mc_y,[6,1]),mc_p,multi_class='ovr')==1,'column-label multiclass OVR')
 print *,'matrix response scorer tests passed'
end program
