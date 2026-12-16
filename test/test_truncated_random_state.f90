program test_truncated_random_state
  use sklearn_common,only:dp,require
  use sklearn_decomposition,only:truncated_svd
  use sklearn_sparse,only:csr_from_dense
  use sklearn_csc,only:csc_from_dense
  use sklearn_legacy_rng,only:legacy_random_state
  implicit none
  type(truncated_svd)::model,repeat
  type(legacy_random_state)::rng,copy
  real(dp)::x(24,7),first,second
  real(dp),allocatable::z(:,:),again(:,:)
  integer::i,j,solver,storage
  character(16),parameter::algorithms(3)=[character(16)::'randomized','arpack','full']
  do j=1,7
    do i=1,24
      x(i,j)=sin(.17_dp*i*j)+cos(.11_dp*i+.3_dp*j)
    end do
  end do
  do solver=1,3
    do storage=0,2
      if(solver==3.and.storage/=0)cycle
      model=truncated_svd(n_components=3,algorithm=algorithms(solver),n_iter=0,n_oversamples=2,random_state=-1)
      repeat=model;call rng%seed(42);first=rng%normal();copy=rng
      select case(storage)
      case(0);z=model%fit_transform(x,rng);again=repeat%fit_transform(x,copy)
      case(1);z=model%fit_transform(csr_from_dense(x),rng);again=repeat%fit_transform(csr_from_dense(x),copy)
      case(2);z=model%fit_transform(csc_from_dense(x),rng);again=repeat%fit_transform(csc_from_dense(x),copy)
      end select
      call require(maxval(abs(z-again))<1.e-12_dp,'TruncatedSVD shared stream replay')
      first=rng%normal();second=copy%normal()
      call require(first==second,'TruncatedSVD borrowed Gaussian cache')
      call require(rng%raw_uint32()==copy%raw_uint32(),'TruncatedSVD borrowed raw tail')
      if(solver==3)then
        call rng%seed(42);first=rng%normal();copy=rng
        call model%fit(x,rng);first=rng%normal();second=copy%normal()
        call require(first==second,'Native full SVD consumes no cached normal')
        call require(rng%raw_uint32()==copy%raw_uint32(),'Native full SVD consumes no random bits')
      end if
    end do
  end do
  print *,'TruncatedSVD shared streams: PASS'
end program
