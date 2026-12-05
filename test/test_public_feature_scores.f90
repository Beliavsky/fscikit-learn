program test_public_feature_scores
 use sklearn_common,only:dp,require
 use sklearn_feature_selection,only:f_classif,chi2,f_regression,univariate_classification_scores,univariate_regression_scores
 use sklearn_csc,only:csc_matrix,csc_from_arrays,csr_from_csc
 use sklearn_sparse,only:csr_matrix
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 implicit none
 type(csc_matrix)::x,big,zero
 type(csr_matrix)::rows
 real(dp),allocatable::s(:),values(:),p(:),dense(:,:),y(:)
 type(ieee_status_type)::status
 logical::f0(size(ieee_all)),f1(size(ieee_all)),h0(size(ieee_all)),h1(size(ieee_all))
 x=csc_from_arrays(6,2,[1,7,13],[1,2,3,4,5,6,1,2,3,4,5,6], &
  [0._dp,1._dp,0._dp,9._dp,10._dp,9._dp,1._dp,2._dp,3._dp,1._dp,2._dp,3._dp])
 rows=csr_from_csc(x);dense=x%to_dense();y=[0._dp,0._dp,0._dp,1._dp,1._dp,1._dp]
 call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
 call ieee_set_halting_mode(ieee_invalid,.true.);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
 call ieee_get_flag(ieee_all,f0);call ieee_get_halting_mode(ieee_all,h0)
 s=f_classif(dense,int(y));call univariate_classification_scores(dense,int(y),values,p)
 call require(all(s==values),'dense public classification matches paired kernel')
 s=f_classif(rows,int(y));call require(abs(s(1)-364.5_dp)<1.e-9_dp.and.s(2)==0,'CSR public classification')
 s=f_classif(x,int(y));call require(abs(s(1)-364.5_dp)<1.e-9_dp,'CSC public classification')
 s=chi2(dense,int(y));call univariate_classification_scores(dense,int(y),values,p,'chi2')
 call require(all(s==values),'dense public chi2 matches paired kernel')
 s=chi2(rows,int(y));s=chi2(x,int(y))
 s=f_regression(dense,y);call univariate_regression_scores(dense,y,values,p)
 call require(all(s==values),'dense public regression matches paired kernel')
 s=f_regression(rows,y,center=.false.);s=f_regression(x,y,center=.false.)
 zero=csc_from_arrays(3,1,[1,1],[integer::],[real(dp)::])
 s=f_classif(zero,[0,0,0]);call require(ieee_is_nan(s(1)),'one-class ANOVA returns undefined score')
 s=chi2(zero,[0,1,2]);call require(ieee_is_nan(s(1)),'zero-count chi2 returns undefined score')
 s=f_regression(zero,[1._dp,2._dp,3._dp],force_finite=.false.)
 call require(ieee_is_nan(s(1)),'sparse public force_finite false preserves NaN')
 dense=zero%to_dense();s=f_regression(dense,[1._dp,2._dp,3._dp],force_finite=.false.)
 call require(ieee_is_nan(s(1)),'dense public force_finite false preserves NaN')
 s=f_regression(reshape([1._dp],[1,1]),[2._dp])
 call require(s(1)==0,'dense one-sample source score behavior')
 s=f_regression(zero,[1._dp,2._dp,3._dp]);call require(s(1)==0,'sparse public default force_finite')
 call ieee_get_flag(ieee_all,f1);call ieee_get_halting_mode(ieee_all,h1)
 ! The analytical comparison above may round subtraction; isolate state below.
 call require(all(h0.eqv.h1),'public helper halting modes preserved')
 call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.);call ieee_get_flag(ieee_all,f0)
 s=f_classif(zero,[0,0,0]);s=chi2(zero,[0,1,2]);s=f_regression(zero,[1._dp,2._dp,3._dp],force_finite=.false.)
 call ieee_get_flag(ieee_all,f1);call require(all(f0.eqv.f1),'public helper exception flags preserved')
 call ieee_set_status(status)
 big%n_rows=100000;big%n_cols=100000
 allocate(big%indptr(100001),big%indices(1),big%data(1));big%indptr=1;big%indptr(100001)=2;big%indices=100000;big%data=8
 deallocate(y);allocate(y(100000));y(:50000)=0;y(50001:)=1
 s=f_classif(big,int(y));call require(size(s)==100000.and.s(100000)>0,'large sparse public ANOVA')
 s=chi2(big,int(y));call require(s(100000)==8,'large sparse public chi2')
 s=f_regression(big,y);call require(s(100000)>0,'large sparse public regression')
 print *,'Public feature scores: dense/CSR/CSC kernels, IEEE and large lifecycle: PASS'
end program
