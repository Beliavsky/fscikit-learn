program test_ard_pinvh
 use sklearn_common,only:dp,require
 use sklearn_ard_pinvh,only:ard_hermitian_inverse
 use,intrinsic::ieee_exceptions
 implicit none
 real(dp)::a(2,2),saved(2,2),b(2,2),want(2,2)
 real(dp),allocatable::empty(:,:),result(:,:)
 logical::flags(size(ieee_all)),post(size(ieee_all)),modes(size(ieee_all)),after(size(ieee_all))
 a=reshape([2._dp,1._dp,9._dp,2._dp],[2,2])*1.e-24_dp;saved=a
 want=reshape([2._dp,-1._dp,-1._dp,2._dp],[2,2])/3.e-24_dp
 call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
 b=ard_hermitian_inverse(a)
 call ieee_get_flag(ieee_all,post);call ieee_get_halting_mode(ieee_all,after)
 call require(all(flags.eqv.post).and.all(modes.eqv.after),'ARD pinvh preserves IEEE status')
 call require(all(a==saved),'ARD pinvh preserves input')
 call require(maxval(abs(b-want))/maxval(abs(want))<1.e-14_dp,'ARD pinvh lower triangle and small scale')
 a=0;a(1,1)=1;a(2,2)=epsilon(1._dp)*2
 b=ard_hermitian_inverse(a)
 call require(b(1,1)==1.and.b(2,2)==0,'ARD pinvh strict relative cutoff')
 a(2,2)=-1;b=ard_hermitian_inverse(a)
 call require(b(2,2)==-1,'ARD pinvh retains negative eigenvalues')
 allocate(empty(0,0));result=ard_hermitian_inverse(empty)
 call require(all(shape(result)==[0,0]),'ARD pinvh empty shape')
 print *,'ARD SciPy pinvh convention: PASS'
end program
