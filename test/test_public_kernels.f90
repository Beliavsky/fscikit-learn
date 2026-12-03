program test_public_kernels
  use sklearn,only:rbf_kernel,polynomial_kernel,sigmoid_kernel,dp
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_common,only:require
  use,intrinsic::iso_fortran_env,only:real32,int64,int8
  use,intrinsic::ieee_arithmetic
  use,intrinsic::ieee_exceptions
  implicit none
  type(csr_matrix),target::x,y
  real(dp),allocatable::d(:,:),a(:,:),b(:,:)
  real(dp)::za(1,1)=1,zb(1,1)=-1,zero(1,1)=0
  logical::flags(size(ieee_all)),after(size(ieee_all)),modes(size(ieee_all)),new_modes(size(ieee_all))
  x=csr_from_arrays(3,3,[1,4,5,5],[3,1,3,2],[1._dp,2._dp,1._dp,3._dp])
  y=csr_from_arrays(3,3,[1,2,3,3],[1,2],[2._dp,1._dp])
  d=rbf_kernel(x,y,gamma=1._dp)
  call require(abs(d(1,1)-exp(-2._dp))<1.e-14_dp,'RBF uses stored-entry CSR norms')
  a=x%to_dense();b=y%to_dense();d=rbf_kernel(a,b,gamma=1._dp)
  call require(abs(d(1,1)-exp(-4._dp))<1.e-14_dp,'dense RBF uses coalesced features')
  d=polynomial_kernel(x,y,degree=2,gamma=1._dp,coef0=0._dp)
  call require(d(1,1)==16.and.d(2,2)==9,'integer polynomial degree')
  d=polynomial_kernel(x,y,degree=1.5_dp,gamma=1._dp,coef0=0._dp)
  call require(d(1,1)==8,'real polynomial degree')
  d=polynomial_kernel(za,zb,degree=1.5_dp,gamma=1._dp,coef0=0._dp)
  call require(ieee_is_nan(d(1,1)),'negative fractional powers retain source NaN')
  d=polynomial_kernel(za,zb,degree=9007199254740993_int64,gamma=1._dp,coef0=0._dp)
  call require(d(1,1)==1,'large integer degree follows float64 power conversion')
  d=sigmoid_kernel(x,y,gamma=[1._dp,0._dp,-1._dp],coef0=0._dp)
  call require(abs(d(1,1)-tanh(4._dp))<1.e-14_dp.and.d(2,2)==0,'legacy gamma row broadcasting')
  d=rbf_kernel(x,y,gamma=reshape([1._dp,0._dp,-1._dp],[3,1]))
  call require(abs(d(1,1)-exp(-2._dp))<1.e-14_dp.and.d(2,1)==1.and.d(3,1)>1,'legacy gamma column broadcasting')
  d=sigmoid_kernel(x,b,gamma=real([1.,2.,3.],real32),coef0=-1)
  call require(abs(d(1,1)-tanh(3._dp))<1.e-14_dp,'mixed input and typed parameters')
  d=polynomial_kernel(za,zb,degree=3,gamma=0._dp,coef0=-0._dp)
  call require(ieee_is_negative(d(1,1)),'polynomial preserves negative signed zero')
  d=rbf_kernel(zero,za,gamma=[int(-128,int8)])
  call require(abs(d(1,1)-exp(-128._dp))<1.e-65_dp,'RBF negates integer arrays in their original dtype')
  d=rbf_kernel(zero,za,gamma=[-huge(0_int64)-1_int64])
  call require(d(1,1)==0,'RBF integer-minimum negation retains source wrapping')
  d=sigmoid_kernel(za,zb,gamma=[.true.],coef0=0)
  call require(abs(d(1,1)-tanh(-1._dp))<1.e-14_dp,'sigmoid supports boolean gamma arrays')
  call require(all(x%indices==[3,1,3,2]).and.all(x%data==[1._dp,2._dp,1._dp,3._dp]),'caller CSR remains raw')
  x%n_cols=1000000000;y%n_cols=x%n_cols
  x%indices=[1000000000,1,1000000000,7];y%indices=[1,7]
  d=rbf_kernel(x,y,gamma=1._dp);call require(abs(d(1,1)-exp(-2._dp))<1.e-14_dp,'billion-feature RBF')
  d=polynomial_kernel(x,y,degree=2,gamma=1._dp,coef0=0._dp);call require(d(1,1)==16,'billion-feature polynomial')
  d=sigmoid_kernel(x,y,gamma=1._dp,coef0=0._dp);call require(abs(d(1,1)-tanh(4._dp))<1.e-14_dp,'billion-feature sigmoid')
  call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_inexact,.true.)
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  d=rbf_kernel(zero,gamma=[ieee_value(0._dp,ieee_positive_inf)])
  call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,new_modes)
  call require(all(flags.eqv.after).and.all(modes.eqv.new_modes),'public kernels preserve IEEE state')
  call require(ieee_is_nan(d(1,1)),'legacy infinite gamma array is not subject to scalar validation')
  print *, 'Public RBF/polynomial/sigmoid and billion-feature kernels passed'
end program
