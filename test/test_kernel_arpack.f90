program test_kernel_arpack
  use sklearn_common,only:dp,require
  use sklearn_kernel_pca,only:kernel_pca
  use sklearn_sparse,only:csr_from_dense
  implicit none
  type(kernel_pca)::model,dense,copied
  real(dp)::x(240,5),q(7,5),basis(80,5),kernel(80,80),weights(5)
  real(dp),allocatable::z(:,:),t(:,:),other(:,:),residual(:,:)
  integer::i,j,nseed
  integer,allocatable::before(:),after(:)
  do j=1,5
    do i=1,240
      x(i,j)=sin(.137_dp*i*j)+.13_dp*j*cos(.031_dp*i)
    end do
  end do
  q=x(:7,:);model%kernel='rbf';model%gamma=.2_dp;model%n_components=3
  model%eigen_solver='arpack';model%random_state=7
  call random_seed(size=nseed);allocate(before(nseed),after(nseed));call random_seed(get=before)
  z=model%fit_transform(csr_from_dense(x));call random_seed(get=after)
  call require(all(before==after),'KernelPCA ARPACK preserves global RNG')
  dense=model;dense%eigen_solver='dense';other=dense%fit_transform(x)
  call require(maxval(abs(model%eigenvalues_-dense%eigenvalues_))<1.e-9_dp,'KernelPCA ARPACK spectrum')
  call require(maxval(abs(z-other))<1.e-8_dp,'KernelPCA ARPACK dense/CSR projections')
  t=model%transform(q);other=model%transform(csr_from_dense(q))
  call require(maxval(abs(t-other))<1.e-10_dp,'KernelPCA ARPACK mixed queries')
  copied=model;model%eigen_solver='auto';z=model%fit_transform(x)
  call require(maxval(abs(z-other_fit(copied,x)))<1.e-8_dp,'KernelPCA automatic ARPACK routing')
  do j=1,5
    do i=1,80
      basis(i,j)=sqrt(2._dp/80)*cos(acos(-1._dp)*j*(i-.5_dp)/80)
    end do
  end do
  weights=[-500._dp,13._dp,7._dp,3._dp,1._dp]
  kernel=matmul(basis*spread(weights,1,80),transpose(basis))
  model%kernel='precomputed';model%eigen_solver='arpack';model%n_components=3
  z=model%fit_transform(kernel)
  call require(maxval(abs(model%eigenvalues_-[13._dp,7._dp,3._dp]))<2.e-11_dp, &
    'KernelPCA selects largest algebraic rather than magnitude eigenvalues')
  residual=matmul(kernel,model%eigenvectors_)-model%eigenvectors_*spread(model%eigenvalues_,1,80)
  call require(maxval(abs(residual))<1.e-10_dp,'KernelPCA independent eigenpair residual')
  model%n_components=80;model%kernel='rbf';z=model%fit_transform(x(:8,:))
  call require(size(z,2)==8,'KernelPCA ARPACK full-rank dense fallback')
  other=copied%transform(q);call require(size(other,2)==3,'KernelPCA copied state is owned')
  print *,'KernelPCA ARPACK, auto, algebraic selection and fallback: PASS'
contains
  function other_fit(fitted,values)result(coords)
    type(kernel_pca),intent(in)::fitted
    real(dp),intent(in)::values(:,:)
    real(dp),allocatable::coords(:,:)
    coords=fitted%transform(values)
  end function
end program
