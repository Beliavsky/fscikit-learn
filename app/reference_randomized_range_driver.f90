program reference_randomized_range_driver
  use sklearn_randomized_range,only:randomized_range_finder
  use sklearn_common,only:dp
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  integer::n,p,k,n_iter,storage,mode,warm,i,j,nnz
  integer,allocatable::ptr(:),cols(:)
  integer(int64)::seed
  real(dp),allocatable::a(:,:),q(:,:),data(:)
  real(dp)::normal(4),uniform(4),discard
  integer(int64)::raw(4)
  character(64)::normalizer
  type(csr_matrix)::sparse
  type(legacy_random_state)::rng
  read(*,*)n,p,k,n_iter,storage,mode,warm,seed
  read(*,'(A)')normalizer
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
    case(0);q=randomized_range_finder(a,k,n_iter,trim(normalizer),int(seed))
    case(1);q=randomized_range_finder(a,k,n_iter,trim(normalizer),seed)
    case(2);q=randomized_range_finder(a,k,n_iter,trim(normalizer),rng)
    case(3);q=randomized_range_finder(a,k,n_iter,trim(normalizer))
    end select
  else
    select case(mode)
    case(0);q=randomized_range_finder(sparse,k,n_iter,trim(normalizer),int(seed))
    case(1);q=randomized_range_finder(sparse,k,n_iter,trim(normalizer),seed)
    case(2);q=randomized_range_finder(sparse,k,n_iter,trim(normalizer),rng)
    case(3);q=randomized_range_finder(sparse,k,n_iter,trim(normalizer))
    end select
  end if
  print *,size(q,1),size(q,2)
  do i=1,size(q,1);write(*,'(*(ES26.17E3,1X))')q(i,:);end do
  if(mode==2)then
    do j=1,4;normal(j)=rng%normal();end do
    do j=1,4;uniform(j)=rng%uniform();end do
    do j=1,4;raw(j)=rng%raw_uint32();end do
    write(*,'(*(ES26.17E3,1X))')normal
    write(*,'(*(ES26.17E3,1X))')uniform
    write(*,*)raw
  end if
end program
