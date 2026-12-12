program test_isomap_solvers
  use sklearn_common,only:dp,require
  use sklearn_manifold,only:isomap
  use sklearn_kernel_pca,only:kernel_pca
  use sklearn_legacy_rng,only:legacy_random_state
  use sklearn_sparse,only:csr_from_dense
  use sklearn_metrics,only:pairwise_distances
  use,intrinsic::ieee_arithmetic,only:ieee_is_nan
  implicit none
  type(isomap)::dense,iterative,sparse,automatic,altered
  type(kernel_pca)::kernel
  type(legacy_random_state)::rng,reference
  real(dp)::x(201,3),stress(240,32),u,v
  real(dp),allocatable::z(:,:),other(:,:),distances(:,:),before(:,:),query(:,:)
  integer::i,j,nseed
  integer,allocatable::initial(:),final(:)
  character(32)::mode
  call require(kernel%eigen_solver=='auto'.and.automatic%eigen_solver=='auto','KernelPCA and Isomap auto defaults')
  do i=1,201
    x(i,:)=[real(i,dp)/37,sin(.11_dp*i),cos(.071_dp*i)]
  enddo
  call get_command_argument(1,mode)
  select case(mode)
  case('solver');dense%eigen_solver='randomized';call dense%fit(x(:40,:));error stop 'invalid Isomap solver accepted'
  case('tol');dense%tol=-1;call dense%fit(x(:40,:));error stop 'negative tolerance accepted'
  case('max_iter');dense%max_iter=-1;call dense%fit(x(:40,:));error stop 'negative iterations accepted'
  case('nonconvergence')
    do j=1,32
      do i=1,240
        stress(i,j)=sqrt(2._dp/240)*sqrt(1+.001_dp*j)*cos(acos(-1._dp)*(i-.5_dp)*j/240)
      enddo
    enddo
    dense%n_neighbors=239;dense%eigen_solver='arpack';dense%max_iter=1
    call dense%fit(stress);error stop 'ARPACK iteration budget ignored'
  end select
  dense%eigen_solver='dense';iterative%eigen_solver='arpack';iterative%tol=1.e-10_dp;iterative%max_iter=1000
  call rng%seed(42);reference=rng;z=dense%fit_transform(x(:40,:),rng)
  u=rng%uniform();v=reference%uniform();call require(u==v,'dense Isomap does not consume ARPACK RNG')
  call rng%seed(42);call reference%seed(42)
  call random_seed(size=nseed);allocate(initial(nseed),final(nseed));call random_seed(get=initial)
  other=iterative%fit_transform(x(:40,:),rng);call random_seed(get=final)
  call require(all(initial==final),'Isomap solver preserves intrinsic global RNG')
  do i=1,40
    u=reference%uniform()
  enddo
  u=rng%uniform();v=reference%uniform();call require(u==v,'ARPACK Isomap consumes n initialization uniforms')
  call require(maxval(abs(iterative%kernel_pca_%eigenvalues_-dense%kernel_pca_%eigenvalues_))<1.e-8_dp,'Isomap solver spectra')
  call require(maxval(abs(matmul(z,transpose(z))-matmul(other,transpose(other))))<1.e-8_dp,'Isomap solver embedding geometry')
  altered=dense;altered%kernel_pca_%eigenvalues_=2*dense%kernel_pca_%eigenvalues_
  call require(ieee_is_nan(altered%reconstruction_error()),'negative reconstruction radicand returns quiet NaN as in Source')
  call require(iterative%kernel_pca_%eigen_solver=='arpack'.and.iterative%kernel_pca_%max_iter==1000.and. &
    iterative%kernel_pca_%tol==1.e-10_dp,'Isomap forwards eigensolver controls')
  distances=pairwise_distances(x(:40,:),x(:40,:));sparse=iterative;sparse%metric='precomputed'
  call rng%seed(42);other=sparse%fit_transform(csr_from_dense(distances,.true.),rng)
  call require(maxval(abs(matmul(other,transpose(other))-matmul(z,transpose(z))))<1.e-8_dp,'CSR precomputed ARPACK geometry')
  before=iterative%transform(x(:5,:));iterative%eigen_solver='dense';iterative%tol=1;iterative%max_iter=1
  query=iterative%transform(x(:5,:));call require(all(query==before),'fitted solver snapshot governs transform')
  call rng%seed(7);call reference%seed(7);other=automatic%fit_transform(x,rng)
  do i=1,201
    u=reference%uniform()
  enddo
  u=rng%uniform();v=reference%uniform();call require(u==v,'default Isomap routes n>200 to ARPACK')
  print *,'Isomap eigensolvers, forwarding and RNG: PASS'
end program
