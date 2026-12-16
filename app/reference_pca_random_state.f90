program reference_pca_random_state
  use sklearn_common,only:dp
  use sklearn_decomposition,only:pca
  use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_csc,only:csc_matrix,csc_from_dense
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  type(pca)::model
  type(legacy_random_state),target::rng
  type(csr_matrix)::rows
  type(csc_matrix)::cols
  real(dp),allocatable::x(:,:),z(:,:)
  integer::n,p,k,storage,solver,white,power,extra,normalizer,borrowed,warm,iteration,operation,i
  integer(int64)::seed,bits
  real(dp)::normal,uniform
  character(16),parameter::solvers(5)=[character(16)::'full','randomized','covariance_eigh','arpack','auto']
  character(8),parameter::norms(4)=[character(8)::'auto','none','LU','QR']
  read(*,*)n,p,k,storage,solver,white,power,extra,normalizer,borrowed,warm,seed,operation
  allocate(x(n,p));read(*,*)x
  rows=csr_from_dense(x);cols=csc_from_dense(x)
  call seed_legacy_uint32(rng,seed)
  if(warm/=0)normal=rng%normal()
  model%n_components=k;model%svd_solver=solvers(solver+1);model%whiten=white/=0
  model%iterated_power=power;model%n_oversamples=extra;model%power_iteration_normalizer=norms(normalizer+1)
  model%random_state=7
  ! A supplied stream overrides even an otherwise invalid constructor seed.
  if(borrowed/=0)model%random_state=-1
  do iteration=1,3
    if(mod(iteration+operation,2)==0)then
      select case(storage)
      case(0);z=model%fit_transform(x,random_state=stream())
      case(1);z=model%fit_transform(rows,random_state=stream())
      case(2);z=model%fit_transform(cols,random_state=stream())
      end select
    else
      select case(storage)
      case(0);call model%fit(x,random_state=stream())
      case(1);call model%fit(rows,random_state=stream())
      case(2);call model%fit(cols,random_state=stream())
      end select
      z=model%transform(x)
    end if
    call emit(model%components_);call vector(model%singular_values_)
    call vector(model%explained_variance_);call vector(model%explained_variance_ratio_)
    call vector(model%mean_);call vector([model%noise_variance_]);call emit(z)
    call emit(model%transform(x));call emit(model%get_covariance())
    call vector(real([model%n_samples_,model%n_features_in_,model%n_components_, &
      findloc(solvers,model%fit_svd_solver_,dim=1)-1],dp))
    do i=1,3
      normal=rng%normal();uniform=rng%uniform();bits=rng%raw_uint32()
      call vector([normal,uniform,real(bits,dp)])
    end do
  end do
contains
  function stream()result(ptr)
    type(legacy_random_state),pointer::ptr
    ptr=>null()
    if(borrowed/=0)ptr=>rng
  end function
  subroutine vector(a)
    real(dp),intent(in)::a(:)
    print *,size(a)
    print '(*(es26.17e3,1x))',a
  end subroutine
  subroutine emit(a)
    real(dp),intent(in)::a(:,:)
    print *,shape(a)
    print '(*(es26.17e3,1x))',reshape(a,[size(a)])
  end subroutine
end program
