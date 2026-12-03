program test_pairwise_products_csr
  use sklearn,only:linear_kernel,cosine_similarity,linear_kernel_csr,cosine_similarity_csr,dp
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_common,only:require
  use,intrinsic::ieee_arithmetic
  use,intrinsic::ieee_exceptions
  implicit none
  type(csr_matrix)::x,y,z
  real(dp),allocatable::d(:,:),a(:,:),b(:,:)
  logical::flags(size(ieee_all)),after(size(ieee_all)),modes(size(ieee_all)),new_modes(size(ieee_all))
  x=csr_from_arrays(3,3,[1,4,5,5],[3,1,3,2],[1._dp,2._dp,1._dp,3._dp])
  y=csr_from_arrays(3,3,[1,2,3,3],[1,2],[2._dp,1._dp])
  d=linear_kernel(x,y);z=linear_kernel_csr(x,y)
  call require(d(1,1)==4.and.d(2,2)==3.and.count(d/=0)==2,'raw sparse linear products')
  call require(all(z%indptr==[1,2,3,3]).and.all(z%indices==[1,2]).and.all(z%data==[4._dp,3._dp]),'typed CSR linear result')
  d=cosine_similarity(x,y);z=cosine_similarity_csr(x,y)
  call require(abs(d(1,1)-2/sqrt(6._dp))<1.e-14_dp.and.d(3,3)==0,'raw cosine normalization and zero rows')
  call require(all(abs(z%data-[2/sqrt(6._dp),1._dp])<1.e-14_dp),'typed CSR cosine result')
  d=cosine_similarity(x);call require(d(1,1)>1.3_dp.and.d(3,3)==0,'raw duplicate self similarity is not clipped')
  z=cosine_similarity_csr(x);call require(z%nnz()==2,'zero rows produce no explicit sparse entries')
  a=x%to_dense();b=y%to_dense()
  d=cosine_similarity(a,b,dense_output=.false.)
  call require(abs(d(1,1)-1/sqrt(2._dp))<1.e-14_dp,'dense output flag is ignored for dense inputs')
  d=linear_kernel(x,b,dense_output=.false.);call require(d(1,1)==4,'mixed sparse/dense remains dense')
  d=linear_kernel(a,y,dense_output=.false.);call require(d(2,2)==3,'mixed dense/sparse remains dense')
  call require(all(x%indices==[3,1,3,2]).and.all(x%data==[1._dp,2._dp,1._dp,3._dp]),'caller CSR remains raw')
  x%n_cols=1000000000;y%n_cols=x%n_cols
  x%indices=[1000000000,1,1000000000,7];y%indices=[1,7]
  z=linear_kernel_csr(x,y);call require(z%nnz()==2.and.z%data(1)==4,'billion-feature sparse output')
  z=cosine_similarity_csr(x,y);call require(abs(z%data(1)-2/sqrt(6._dp))<1.e-14_dp,'billion-feature cosine output')
  x=csr_from_arrays(1,1,[1,3],[1,1],[1.e308_dp,-1.e308_dp]);y=x
  call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_inexact,.true.)
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  z=linear_kernel_csr(x,y)
  call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,new_modes)
  call require(all(flags.eqv.after).and.all(modes.eqv.new_modes),'sparse product preserves IEEE state')
  call require(z%nnz()==1.and.ieee_is_nan(z%data(1)),'sparse output retains arithmetic NaNs')
  z=cosine_similarity_csr(x,y);call require(z%nnz()==0,'overflowed normalization produces structural zero')
  print *, 'Public linear/cosine typed products passed'
end program
