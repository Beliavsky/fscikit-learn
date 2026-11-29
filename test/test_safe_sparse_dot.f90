program test_safe_sparse_dot
  use sklearn_sparse_dot,only:safe_sparse_dot
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_positive_inf,ieee_is_nan,ieee_is_finite
  use,intrinsic::ieee_exceptions,only:ieee_get_halting_mode,ieee_overflow,ieee_get_flag
  implicit none
  real(dp)::a(2,2),b(2,2),scalar,inf
  real(dp),allocatable::matrix(:,:),vector(:),tensor(:,:,:),four(:,:,:,:)
  type(csr_matrix)::sa,sb,product,copy
  logical::before,after,flag
  a(1,:)=[1._dp,2._dp];a(2,:)=[3._dp,4._dp]
  b(1,:)=[5._dp,6._dp];b(2,:)=[7._dp,8._dp]
  call safe_sparse_dot(a,b,matrix)
  call require(all(matrix(1,:)==[19,22]).and.all(matrix(2,:)==[43,50]),'dense dot example')
  sa=csr_from_dense(a);sb=csr_from_dense(b)
  call safe_sparse_dot(sa,sb,product)
  call require(all(product%indices==[2,1,2,1]),'Source reverse-discovery CSR storage order')
  call require(all(product%data==[22,19,50,43]),'Source CSR product values')
  copy=product;product%data=0;call require(all(copy%data==[22,19,50,43]),'CSR product owns arrays')
  call safe_sparse_dot(sa,sb,matrix);call require(all(matrix==matmul(a,b)),'declared dense CSR result')
  call safe_sparse_dot(sa,[1._dp,2._dp],vector);call require(all(vector==[5,11]),'CSR times vector')
  call safe_sparse_dot([1._dp,2._dp],sb,vector);call require(all(vector==[19,22]),'vector times CSR')
  call safe_sparse_dot([1._dp,2._dp],[3._dp,4._dp],scalar);call require(scalar==11,'vector scalar dot')
  call safe_sparse_dot(reshape([1._dp,2._dp,3._dp,4._dp],[1,2,2]), &
    reshape([1._dp,2._dp,3._dp,4._dp],[1,2,2]),four)
  call require(all(shape(four)==[1,2,1,2]).and.four(1,1,1,1)==7,'tensor contraction axes')
  call safe_sparse_dot(sa,reshape([1._dp,2._dp,3._dp,4._dp],[1,2,2]),tensor)
  call require(all(shape(tensor)==[2,1,2]).and.tensor(1,1,1)==5,'CSR tensor axes')
  inf=ieee_value(0._dp,ieee_positive_inf)
  sa=csr_from_arrays(1,1,[1,2],[1],[0._dp]);sb=csr_from_arrays(1,1,[1,2],[1],[inf])
  call safe_sparse_dot(sa,sb,product)
  call require(product%nnz()==1.and.ieee_is_nan(product%data(1)),'stored zero times infinity retains NaN')
  sa=csr_from_arrays(1,1,[1,1],[integer::],[real(dp)::])
  call safe_sparse_dot(sa,sb,product);call require(product%nnz()==0,'structural zero skips infinity')
  call ieee_get_halting_mode(ieee_overflow,before)
  call safe_sparse_dot([1.e308_dp,0._dp,1.e308_dp],[2._dp,2._dp,-2._dp],scalar)
  call require(.not.ieee_is_finite(scalar).and..not.ieee_is_nan(scalar),'dense fused overflow follows BLAS')
  call ieee_get_halting_mode(ieee_overflow,after);call ieee_get_flag(ieee_overflow,flag)
  call require((before.eqv.after).and..not.flag,'dense FMA restores caller IEEE state')
  print *,'safe_sparse_dot dense ranks, CSR storage, ownership and IEEE: PASS'
end program
