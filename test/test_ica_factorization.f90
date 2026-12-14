program test_ica_factorization
 use sklearn_common,only:dp,require
 use sklearn_ica_factorization,only:ica_svd_whitening,ica_mixing_inverse
 use sklearn_fast_ica,only:fast_ica
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 implicit none
 type(fast_ica)::model
 real(dp)::a(2,2),x(19,2)
 real(dp),allocatable::w(:,:),mix(:,:),z(:,:)
 integer::i
 a=0;a(1,1)=1;a(2,2)=2*epsilon(1._dp);mix=ica_mixing_inverse(a)
 call require(mix(1,1)==1.and.mix(2,2)==0,'SciPy pseudoinverse strict default cutoff')
 a(2,2)=4*epsilon(1._dp);mix=ica_mixing_inverse(a)
 call require(mix(2,2)==1/a(2,2),'pseudoinverse retains singular value above cutoff')
 a=0;mix=ica_mixing_inverse(a)
 call require(all(mix==0),'zero-rank pseudoinverse')
 do i=1,19
  x(i,:)=[sin(.31_dp*i),cos(.73_dp*i)*1.e-17_dp]
 end do
 x=x-spread(sum(x,dim=1)/19,1,19)
 w=ica_svd_whitening(x,2)
 call require(all(ieee_is_finite(w)).and.maxval(abs(w(2,:)))>1.e15_dp,'tiny positive whitening singular values remain usable')
 model%n_components=2;model%max_iter=1;model%fun='cube';z=model%fit_transform(x)
 call require(all(ieee_is_finite(model%components_)).and.all(ieee_is_finite(z)),'FastICA fits strongly scaled independent features')
 call require(all(shape(model%mixing_)==[2,2]),'mixing matrix dimensions')
 print *, 'ICA economy factors, positive tiny singular values and SciPy pinv cutoff: PASS'
end program
