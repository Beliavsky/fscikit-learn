program test_mutual_information_score
 use sklearn_common,only:dp,require
 use sklearn_mutual_information_score,only:mutual_info_score
 use sklearn_sparse,only:csr_matrix,csr_from_arrays
 use sklearn_feature_extraction,only:feature_string
 use,intrinsic::iso_fortran_env,only:int64
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 implicit none
 integer::y(4)=[0,0,1,1],p(4)=[0,1,0,1]
 integer(int64)::big(4),table(2,2)
 type(feature_string)::words(4)
 type(csr_matrix)::sparse
 real(dp)::a,b,value
 logical::flags(size(ieee_all)),modes(size(ieee_all)),after(size(ieee_all)),after_modes(size(ieee_all))
 big=[huge(1_int64),huge(1_int64),huge(1_int64)-1,huge(1_int64)-1]
 words(1)%text='a';words(2)%text='a';words(3)%text='b';words(4)%text='b'
 call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_inexact,.true.)
 call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
 value=mutual_info_score(big,words)
 call require(abs(value-log(2._dp))<1.e-15_dp,'MI exact int64/string identities')
 call require(mutual_info_score(y,real(p,dp)*.5_dp)==0,'MI fractional independent labels')
 a=mutual_info_score(contingency=reshape([1,0,1,3],[2,2]))
 sparse=csr_from_arrays(2,2,[1,4,5],[2,1,1,2],[1._dp,1.6_dp,.6_dp,3._dp])
 b=mutual_info_score(contingency=sparse)
 call require(abs(a-b)<1.e-15_dp,'CSR count truncation before duplicate summation')
 call require(all(sparse%data==[1._dp,1.6_dp,.6_dp,3._dp]),'MI leaves raw CSR storage unchanged')
 call require(mutual_info_score([1],[2],contingency=reshape([2,0,0,2],[2,2]))>0,'contingency ignores labels')
 call require(mutual_info_score(contingency=reshape([.false.,.true.],[1,2]))==0,'one-axis logical contingency')
 table=0;table(1,1)=4294967296_int64;table(2,2)=4294967296_int64
 value=mutual_info_score(contingency=table)
 call require(.not.ieee_is_finite(value).and..not.ieee_is_nan(value),'Source modular outer-product infinity')
 value=mutual_info_score(contingency=reshape([-1,2,2,1],[2,2]))
 call require(ieee_is_nan(value),'Source negative-count NaN retained quietly')
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
 call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'MI preserves IEEE state')
 print *,'Mutual information typed labels, dense/CSR counts, conversion, overflow and IEEE state: PASS'
end program
