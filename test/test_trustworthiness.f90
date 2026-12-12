program test_trustworthiness
 use sklearn,only:dp,trustworthiness,csr_matrix,csr_from_dense
 use sklearn_common,only:require
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
 implicit none
 real(dp)::x(5,1),z(5,1),value,expected,bad(4,1),matrix(5,5)
 type(csr_matrix)::sx,sz
 character(32)::arg
 x(:,1)=[0._dp,1._dp,3._dp,6._dp,10._dp]
 z(:,1)=[0._dp,10._dp,1._dp,3._dp,6._dp]
 sx=csr_from_dense(x);sz=csr_from_dense(z)
 call get_command_argument(1,arg)
 select case(arg)
 case('neighbors_zero');value=trustworthiness(x,z,n_neighbors=0);error stop 'accepted zero neighbors'
 case('neighbors_large');value=trustworthiness(x,z,n_neighbors=3);error stop 'accepted large neighbors'
 case('shape');bad=0;value=trustworthiness(x,bad,n_neighbors=1);error stop 'accepted row mismatch'
 case('csr_precomputed')
  matrix=1;sx=csr_from_dense(matrix,.true.);value=trustworthiness(sx,z,1,'precomputed');error stop 'accepted CSR precomputed'
 case('csr_metric');value=trustworthiness(sx,z,1,'chebyshev');error stop 'accepted unsupported sparse metric'
 case('nonfinite_embedding');z(1,1)=ieee_value(0._dp,ieee_quiet_nan);value=trustworthiness(x,z,1);error stop 'accepted NaN embedding'
 end select
 expected=2._dp/3
 call require(abs(trustworthiness(x,z,1)-expected)<1.e-15_dp,'independent rank penalty')
 call require(abs(trustworthiness(sx,z,1)-expected)<1.e-15_dp,'CSR original features')
 call require(abs(trustworthiness(x,sz,1)-expected)<1.e-15_dp,'CSR embedding')
 call require(abs(trustworthiness(sx,sz,1)-expected)<1.e-15_dp,'both CSR')
 call require(trustworthiness(x,x,1,'cityblock')==1,'identity neighborhoods under monotone distance')
 value=trustworthiness(sx,sz,n_neighbors=1,metric=absolute_distance)
 call require(abs(value-expected)<1.e-15_dp,'callable metric on CSR features')
 call require(all(x(:,1)==[0._dp,1._dp,3._dp,6._dp,10._dp]),'original features preserved')
 print *,'trustworthiness dense/CSR and callbacks passed'
contains
 real(dp)function absolute_distance(a,b)result(value)
  real(dp),intent(in)::a(:),b(:)
  value=sum(abs(a-b))
 end function
end program
