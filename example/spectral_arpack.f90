program spectral_arpack_example
  use sklearn,only:dp,spectral_embedding,csr_from_dense
  implicit none
  type(spectral_embedding)::model
  real(dp)::x(64,3)
  real(dp),allocatable::z(:,:),other(:,:)
  integer::i,j
  do j=1,3
    do i=1,64
      x(i,j)=sin(.17_dp*i*j)+.02_dp*i*j
    end do
  end do
  model%affinity='rbf';model%gamma=.3_dp;model%n_components=2
  model%eigen_solver='arpack';model%random_state=7;model%eigen_tol=1.e-9_dp
  z=model%fit_transform(csr_from_dense(x))
  print *,'Spectral backend/status:',trim(model%eigen_solver_used_),model%eigen_info_
  model%eigen_solver='lobpcg';other=model%fit_transform(x)
  if(any(shape(z)/=[64,2]).or.maxval(abs(z-other))>1.e-6_dp)error stop 'spectral solver comparison'
  print *,'Spectral backend/status:',trim(model%eigen_solver_used_),model%eigen_info_
  print *,'Spectral embedding shape:',shape(z)
end program
