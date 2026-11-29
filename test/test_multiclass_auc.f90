program test_multiclass_auc
 use sklearn_metrics,only:roc_auc_score,roc_auc_score_raw
 use sklearn_common,only:dp,require
 use,intrinsic::ieee_arithmetic,only:ieee_is_nan
 implicit none
 integer::y(6),i
 real(dp)::p(6,3),value,w(6)
 real(dp),allocatable::raw(:)
 y=[-4,2,9,-4,2,9];p=.1_dp
 do i=1,6
  p(i,mod(i-1,3)+1)=.8_dp
 end do
 w=[0._dp,1._dp,2._dp,3._dp,4._dp,5._dp]
 value=roc_auc_score(y,p,multi_class='ovr')
 call require(value==1,'perfect multiclass OVR')
 value=roc_auc_score(y,p,multi_class='ovo',average='weighted')
 call require(value==1,'perfect multiclass OVO')
 value=roc_auc_score(y,p,multi_class='ovr',average='micro',sample_weight=w)
 call require(value==1,'weighted micro uses row-major labels/scores/weights')
 raw=roc_auc_score_raw(y,p,multi_class='ovr')
 call require(size(raw)==3.and.all(raw==1),'per-class ROC AUC values')
 ! Explicit absent class: weighted OVR suppresses zero-support NaN, macro retains it.
 value=roc_auc_score(y(:2),p(:2,:),multi_class='ovr',labels=[-4,2,9],average='weighted')
 call require(value==1,'weighted OVR suppresses absent class')
 value=roc_auc_score(y(:2),p(:2,:),multi_class='ovr',labels=[-4,2,9])
 call require(ieee_is_nan(value),'macro OVR retains absent-class NaN')
 value=roc_auc_score(y(:2),p(:2,:),multi_class='ovo',labels=[-4,2,9])
 call require(value==1,'OVO considers only observed class pairs')
 value=roc_auc_score(y,p,multi_class='ovr',average='weighted',sample_weight=0*w)
 call require(value==0,'weighted OVR returns zero for zero support')
 call require(roc_auc_score([0,1],[0._dp,1._dp])==1,'binary generic ABI preserved')
 print *,'multiclass ROC AUC tests passed'
end program
