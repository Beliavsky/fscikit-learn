program test_ridge_covariance_product
  use sklearn_common,only:dp,require
  use sklearn_ridge_covariance_product,only:ridge_covariance_product
  use,intrinsic::ieee_arithmetic,only:ieee_is_negative
  implicit none
  real(dp)::q(2,2)=reshape([1._dp,3._dp,2._dp,4._dp],[2,2]),weights(2)=[2._dp,-1._dp]
  real(dp)::zeros(2,2),single(1,1),empty(3,0)
  real(dp),allocatable::a(:,:)
  a=ridge_covariance_product(q,weights)
  call require(all(a==reshape([-2._dp,-2._dp,-2._dp,2._dp],[2,2])),'weighted factor analytic product')
  call require(all(q==reshape([1._dp,3._dp,2._dp,4._dp],[2,2])).and.all(weights==[2._dp,-1._dp]), &
    'weighted factor product preserves caller inputs')
  zeros=-0._dp;a=ridge_covariance_product(zeros,weights)
  call require(all(a==0).and..not.any(ieee_is_negative(a)),'zero factor product sign')
  single=2;a=ridge_covariance_product(single,[3._dp])
  call require(a(1,1)==12,'singleton weighted factor product')
  a=ridge_covariance_product(empty,[real(dp)::])
  call require(all(shape(a)==[3,3]).and.all(a==0),'empty covariance contraction is zero')
  print *,'Ridge covariance weighted factors, singletons, empty contraction and preservation: PASS'
end program
