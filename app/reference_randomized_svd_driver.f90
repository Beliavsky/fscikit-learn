program reference_randomized_svd_driver
  use sklearn_randomized_svd,only:randomized_svd,randomized_svd_result
  use sklearn_common,only:dp
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  integer::n,p,k,n_iter,storage,mode,warm,i,j,nnz,extra,trans,flip
  integer,allocatable::iterations
  logical,allocatable::orientation
  type(randomized_svd_result)::out
  integer,allocatable::ptr(:),cols(:)
  integer(int64)::seed
  real(dp),allocatable::a(:,:),data(:)
  real(dp)::normal(4),uniform(4),discard
  integer(int64)::raw(4)
  character(64)::normalizer,driver
  type(csr_matrix)::sparse
  type(legacy_random_state)::rng
  read(*,*)n,p,k,n_iter,storage,mode,warm,seed,extra,trans,flip
  if(n_iter>=0)then
    allocate(iterations);iterations=n_iter
  end if
  if(trans>=0)then
    allocate(orientation);orientation=trans==1
  end if
  read(*,'(A)')normalizer
  read(*,'(A)')driver
  if(storage/=2)allocate(a(n,p))
  if(storage==2)then
    read(*,*)nnz;allocate(ptr(n+1),cols(nnz),data(nnz))
    read(*,*)ptr;read(*,*)cols;read(*,*)data
    sparse=csr_from_arrays(n,p,ptr,cols,data)
  else
    do i=1,n;read(*,*)a(i,:);end do
    if(storage==1)sparse=csr_from_dense(a)
  end if
  if(mode==2)then
    call seed_legacy_uint32(rng,seed)
    do i=1,warm;discard=rng%normal();end do
  end if
  if(storage==0)then
    select case(mode)
    case(0);out=randomized_svd(a,k,n_oversamples=extra,n_iter=iterations,power_iteration_normalizer=trim(normalizer), &
      transpose=orientation,flip_sign=flip/=0,random_state=int(seed),svd_lapack_driver=trim(driver))
    case(1);out=randomized_svd(a,k,n_oversamples=extra,n_iter=iterations,power_iteration_normalizer=trim(normalizer), &
      transpose=orientation,flip_sign=flip/=0,random_state=seed,svd_lapack_driver=trim(driver))
    case(2);out=randomized_svd(a,k,n_oversamples=extra,n_iter=iterations,power_iteration_normalizer=trim(normalizer), &
      transpose=orientation,flip_sign=flip/=0,random_state=rng,svd_lapack_driver=trim(driver))
    case(3);out=randomized_svd(a,k,n_oversamples=extra,n_iter=iterations,power_iteration_normalizer=trim(normalizer), &
      transpose=orientation,flip_sign=flip/=0,svd_lapack_driver=trim(driver))
    end select
  else
    select case(mode)
    case(0);out=randomized_svd(sparse,k,n_oversamples=extra,n_iter=iterations,power_iteration_normalizer=trim(normalizer), &
      transpose=orientation,flip_sign=flip/=0,random_state=int(seed),svd_lapack_driver=trim(driver))
    case(1);out=randomized_svd(sparse,k,n_oversamples=extra,n_iter=iterations,power_iteration_normalizer=trim(normalizer), &
      transpose=orientation,flip_sign=flip/=0,random_state=seed,svd_lapack_driver=trim(driver))
    case(2);out=randomized_svd(sparse,k,n_oversamples=extra,n_iter=iterations,power_iteration_normalizer=trim(normalizer), &
      transpose=orientation,flip_sign=flip/=0,random_state=rng,svd_lapack_driver=trim(driver))
    case(3);out=randomized_svd(sparse,k,n_oversamples=extra,n_iter=iterations,power_iteration_normalizer=trim(normalizer), &
      transpose=orientation,flip_sign=flip/=0,svd_lapack_driver=trim(driver))
    end select
  end if
  call matrix('u',out%u);call matrix('s',reshape(out%s,[1,size(out%s)]));call matrix('vt',out%vt)
  if(mode==2)then
    do j=1,4;normal(j)=rng%normal();end do
    do j=1,4;uniform(j)=rng%uniform();end do
    do j=1,4;raw(j)=rng%raw_uint32();end do
    write(*,'(*(ES26.17E3,1X))')normal
    write(*,'(*(ES26.17E3,1X))')uniform
    write(*,*)raw
  end if
contains
  subroutine matrix(name,x)
    character(*),intent(in)::name
    real(dp),intent(in)::x(:,:)
    integer::row
    print *,name,size(x,1),size(x,2)
    do row=1,size(x,1);write(*,'(*(ES26.17E3,1X))')x(row,:);end do
  end subroutine
end program
