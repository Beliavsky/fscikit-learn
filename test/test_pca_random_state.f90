program test_pca_random_state
  use sklearn_common,only:dp,require
  use sklearn_decomposition,only:pca
  use sklearn_legacy_rng,only:legacy_random_state
  use sklearn_sparse,only:csr_from_dense
  use sklearn_csc,only:csc_from_dense
  implicit none
  type(pca)::model,repeat
  type(legacy_random_state)::rng,copy
  real(dp)::x(32,11),first,second
  real(dp),allocatable::z(:,:),again(:,:)
  integer::i,j,solver,storage
  character(16),parameter::solvers(5)=[character(16)::'full','covariance_eigh','randomized','arpack','auto']
  do j=1,11
    do i=1,32
      x(i,j)=sin(.17_dp*i*j)+cos(.11_dp*i+.3_dp*j)
    end do
  end do
  do solver=1,5
    do storage=0,2
      if(storage/=0.and.(solver==1.or.solver==3))cycle
      model=pca(n_components=3,svd_solver=solvers(solver),iterated_power=0,n_oversamples=2,random_state=-1)
      call rng%seed(42);first=rng%normal();copy=rng;repeat=model
      select case(storage)
      case(0);z=model%fit_transform(x,rng);again=repeat%fit_transform(x,copy)
      case(1);z=model%fit_transform(csr_from_dense(x),rng);again=repeat%fit_transform(csr_from_dense(x),copy)
      case(2);z=model%fit_transform(csc_from_dense(x),rng);again=repeat%fit_transform(csc_from_dense(x),copy)
      end select
      call require(maxval(abs(z-again))<1.e-12_dp,'PCA borrowed stream replay')
      first=rng%normal();second=copy%normal()
      call require(first==second,'PCA borrowed cached Gaussian replay')
      call require(rng%raw_uint32()==copy%raw_uint32(),'PCA borrowed stream tail')
      if(model%fit_svd_solver_=='full'.or.model%fit_svd_solver_=='covariance_eigh')then
        call rng%seed(42);first=rng%normal();copy=rng
        call model%fit(x,rng)
        first=rng%normal();second=copy%normal()
        call require(first==second,'PCA deterministic solvers leave Gaussian cache untouched')
        call require(rng%raw_uint32()==copy%raw_uint32(),'PCA deterministic solvers consume no random bits')
      end if
    end do
  end do
  print *,'PCA borrowed streams: PASS'
end program
