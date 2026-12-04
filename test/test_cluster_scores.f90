program test_cluster_scores
 use sklearn_common,only:dp,require
 use sklearn_cluster_scores,only:calinski_harabasz_score,davies_bouldin_score
 use sklearn_feature_extraction,only:feature_string
 use,intrinsic::iso_fortran_env,only:int64
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 implicit none
 real(dp)::x(4,1),y(4,2),ch,db,value
 integer::labels(4)=[0,0,1,1],column(4,1)
 integer(int64)::long_labels(4)
 type(feature_string)::text(4)
 logical::flags(size(ieee_all)),modes(size(ieee_all)),after(size(ieee_all)),after_modes(size(ieee_all))
 x(:,1)=[0._dp,1._dp,3._dp,4._dp];column(:,1)=labels
 call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_inexact,.true.)
 call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
 ch=calinski_harabasz_score(x,labels);db=davies_bouldin_score(x,labels)
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
 call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'cluster scores preserve IEEE state')
 call require(abs(ch-18._dp)<1.e-14_dp.and.abs(db-1._dp/3)<1.e-14_dp,'analytic CH and DB values')
 long_labels=[huge(1_int64),huge(1_int64),-huge(1_int64),-huge(1_int64)]
 call require(calinski_harabasz_score(x,long_labels)==ch,'int64 labels retain exact cluster identities')
 call require(davies_bouldin_score(x,column)==db,'column labels')
 text(1)%text='a';text(2)%text='a';text(3)%text='b ';text(4)%text='b '
 call require(calinski_harabasz_score(x,text)==ch,'variable-length string labels')
 y(:,1)=x(:,1)*1.e-12_dp;y(:,2)=0
 call require(davies_bouldin_score(y,labels)==0,'Source allclose shortcut for tiny scatter')
 y=0;y(:,1)=[-1._dp,1._dp,-2._dp,2._dp]
 call require(davies_bouldin_score(y,labels)==0,'Source coincident-centroid shortcut')
 y=0;call require(calinski_harabasz_score(y,labels)==1,'zero within-cluster CH dispersion')
 y=1.e308_dp;value=calinski_harabasz_score(y,labels)
 call require(ieee_is_nan(value),'quiet CH overflow retains Source NaN')
 print *,'Calinski-Harabasz/Davies-Bouldin scores, typed labels, degenerate geometry and IEEE state: PASS'
end program
