program reference_nca_random_state
  use sklearn_common,only:dp
  use sklearn_nca,only:neighborhood_components_analysis
  use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  type(neighborhood_components_analysis)::model
  type(legacy_random_state),target::rng
  real(dp),allocatable::x(:,:),q(:,:),z(:,:),initial(:,:)
  integer,allocatable::y(:)
  integer::n,p,k,m,borrowed,warm,white_cache,operation,callbacks,iteration,i,callback_count
  integer(int64)::seed,bits
  real(dp)::normal,uniform
  character(16)::method
  read(*,*)n,p,k,m,borrowed,warm,white_cache,seed,operation,callbacks
  read(*,*)method
  allocate(x(n,p),q(m,p),y(n),initial(k,p));read(*,*)x;read(*,*)y;read(*,*)q;read(*,*)initial
  call seed_legacy_uint32(rng,seed)
  if(white_cache/=0)normal=rng%normal()
  model%n_components=k;model%init=method;model%max_iter=1;model%tol=1.e-7_dp
  model%random_state=7;model%warm_start=warm/=0
  if(borrowed/=0)model%random_state=-1
  if(method=='matrix')model%init_matrix=initial
  if(callbacks/=0)model%callback=>on_iteration
  do iteration=1,3
    callback_count=0
    if(mod(iteration+operation,2)==0)then
      z=model%fit_transform(x,y,random_state=stream())
    else
      call model%fit(x,y,random_state=stream());z=model%transform(x)
    end if
    call emit(model%initial_components_);call emit(model%components_)
    call emit(z);call emit(model%transform(q));call vector([model%objective_])
    call emit(model%gradient_)
    call vector(real([model%n_features_in_,size(model%components_,1),callback_count],dp))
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
  subroutine on_iteration(transformation,iteration)
    real(dp),intent(in)::transformation(:)
    integer,intent(in)::iteration
    callback_count=callback_count+1
    normal=rng%normal()
  end subroutine
  subroutine vector(a)
    real(dp),intent(in)::a(:)
    print *,size(a);print '(*(es26.17e3,1x))',a
  end subroutine
  subroutine emit(a)
    real(dp),intent(in)::a(:,:)
    print *,shape(a);print '(*(es26.17e3,1x))',reshape(a,[size(a)])
  end subroutine
end program
