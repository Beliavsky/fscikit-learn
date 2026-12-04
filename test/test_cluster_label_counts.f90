program test_cluster_label_counts
 use sklearn_common,only:dp,require
 use sklearn_cluster_information,only:entropy,contingency_matrix,contingency_matrix_csr, &
  pair_confusion_matrix,fowlkes_mallows_score
 use sklearn_sparse,only:csr_matrix
 use sklearn_feature_extraction,only:feature_string
 use,intrinsic::iso_fortran_env,only:int64
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 implicit none
 integer(int64)::y(4),pairs(2,2)
 integer(int64),allocatable::table(:,:)
 type(feature_string)::s(4)
 type(csr_matrix)::csr
 real(dp)::x(4),value
 real(dp),allocatable::smoothed(:,:)
 complex(dp)::z(4)
 logical::flags(size(ieee_all)),modes(size(ieee_all)),after(size(ieee_all)),after_modes(size(ieee_all))
 y=[huge(1_int64),huge(1_int64),huge(1_int64)-1,huge(1_int64)-1]
 s(1)%text='a';s(2)%text='a';s(3)%text='b';s(4)%text='b'
 x=[ieee_value(0._dp,ieee_quiet_nan),ieee_value(0._dp,ieee_positive_inf), &
  ieee_value(0._dp,ieee_quiet_nan),ieee_value(0._dp,ieee_negative_inf)]
 z=cmplx([1._dp,1._dp,2._dp,2._dp],[2._dp,2._dp,1._dp,1._dp],dp)
 call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_inexact,.true.)
 call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
 table=contingency_matrix(y,s);csr=contingency_matrix_csr(y,s)
 call require(all(table==int(csr%to_dense(),int64)),'typed dense and CSR contingency agree')
 call require(all(csr%indptr==[1,2,3]).and.all(csr%indices==[2,1]),'sorted exact int64 contingency categories')
 pairs=pair_confusion_matrix(y,[.true.,.true.,.false.,.false.])
 call require(pairs(1,1)==8.and.pairs(2,2)==4.and.sum(pairs)==12,'typed ordered pair counts')
 call require(fowlkes_mallows_score(y,s,sparse=.true.)==1,'typed Fowlkes-Mallows labels')
 call require(abs(entropy(z)-log(2._dp))<1.e-15_dp,'complex label entropy')
 value=entropy(x)
 call require(abs(value-1.5_dp*log(2._dp))<1.e-15_dp,'NaN and infinity entropy identities')
 table=contingency_matrix(x,[1,2,1,3]);csr=contingency_matrix_csr(x,[1,2,1,3])
 call require(all(table==int(csr%to_dense(),int64)).and.sum(table)==4,'nonfinite contingency labels accepted')
 smoothed=contingency_matrix(y,s,eps=.25_dp)
 call require(all(smoothed==real(contingency_matrix(y,s),dp)+.25_dp),'typed contingency smoothing')
 call require(entropy([integer::])==1,'empty entropy')
 csr=contingency_matrix_csr([integer::],[integer::])
 call require(csr%n_rows==0.and.csr%n_cols==0.and.all(csr%indptr==1),'empty CSR contingency')
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
 call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'cluster label counts preserve IEEE state')
 print *,'Typed entropy/contingency/pair counts, sparse output, nonfinite identities and IEEE state: PASS'
end program
