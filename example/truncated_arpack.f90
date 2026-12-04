program truncated_arpack_example
  use sklearn,only:dp,truncated_svd,csr_matrix,csr_from_dense
  implicit none
  type(truncated_svd)::model
  type(csr_matrix)::x
  real(dp)::values(8,4)
  real(dp),allocatable::z(:,:),projected(:,:),restored(:,:)
  integer::i
  do i=1,8
    values(i,:)=[real(i,dp),sin(real(i,dp)),0._dp,real(mod(i,3),dp)]
  end do
  x=csr_from_dense(values)
  model%algorithm='arpack';model%n_components=2
  model%tol=.001_dp;model%random_state=7
  z=model%fit_transform(x);projected=model%transform(x)
  if(any(z/=projected))error stop 'positive-tolerance projection mismatch'
  restored=model%inverse_transform(z)
  print *,'TruncatedSVD ARPACK singular values:',model%singular_values_
  print *,'Latent/reconstructed shapes:',shape(z),shape(restored)
end program
