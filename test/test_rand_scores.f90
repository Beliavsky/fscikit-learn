program test_rand_scores
 use sklearn_common,only:dp,require
 use sklearn_rand_scores,only:rand_score,adjusted_rand_score
 use sklearn_feature_extraction,only:feature_string
 use,intrinsic::iso_fortran_env,only:int64,real32
 use,intrinsic::ieee_exceptions
 implicit none
 integer::y(4)=[0,0,1,1],p(4)=[0,1,0,1],i
 integer(int64)::a(4)
 type(feature_string)::s(4)
 type(feature_string)::empty_strings(0)
 integer,allocatable::large(:),other(:)
 class(*),allocatable::empty(:)
 logical::flags(size(ieee_all)),modes(size(ieee_all)),after(size(ieee_all)),after_modes(size(ieee_all))
 a=[huge(1_int64),huge(1_int64),huge(1_int64)-1,huge(1_int64)-1]
 s(1)%text='a';s(2)%text='a';s(3)%text='b';s(4)%text='b'
 call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_inexact,.true.)
 call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
 call require(abs(rand_score(y,p)-1._dp/3)<epsilon(1._dp),'analytic Rand index')
 call require(adjusted_rand_score(y,p)==-.5_dp,'analytic adjusted Rand index')
 call require(adjusted_rand_score(a,real(p,real32)/2)==-.5_dp,'exact int64 and fractional real32 labels')
 call require(rand_score(s,p/=0)==rand_score(y,p),'string and logical label partitions')
 call require(rand_score([integer::],[integer::])==1,'empty Rand convention')
 call require(adjusted_rand_score([integer::],[integer::])==1,'empty ARI convention')
 allocate(integer::empty(0))
 call require(rand_score(empty,empty)==1.and.adjusted_rand_score(empty,empty)==1,'empty polymorphic descriptors')
 call require(rand_score(empty_strings,empty_strings)==1,'empty variable-length strings')
 call require(adjusted_rand_score([1],[2])==1,'one-sample ARI convention')
 call require(rand_score([1,2,3],[3,2,1])==1,'singleton partitions')
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
 call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'Rand scores preserve IEEE state')
 allocate(large(100000),other(100000))
 do i=1,size(large)
  large(i)=mod(i,2);other(i)=mod(i/2,2)
 end do
 call require(abs(adjusted_rand_score(large,other)+1._dp/99998)<1.e-18_dp,'pair products exceed int64 range')
 print *,'Rand scores, empty/typed partitions, wide integer products and IEEE state: PASS'
end program
