program reference_nystroem_rng
  use sklearn_kernel_approximation,only:nystroem
  use sklearn_common,only:dp
  use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  type(nystroem)::model
  type(legacy_random_state)::rng,probe
  type(csr_matrix)::s,t
  real(dp),allocatable::x(:,:),q(:,:),design(:,:),z(:,:),query(:,:)
  real(dp)::normals(4),uniforms(4),discard
  integer(int64)::seed,raw(4)
  integer::n,p,m,k,mode,warm,first,second,kernel,method,i,j,stage,storage
  read(*,*)n,p,m,k,seed,mode,warm,first,second,kernel,method
  allocate(x(n,p),q(m,p))
  do i=1,n;read(*,*)x(i,:);end do
  do i=1,m;read(*,*)q(i,:);end do
  call seed_legacy_uint32(rng,seed)
  do i=1,warm;discard=rng%normal();end do
  model%n_components=k;model%random_state=seed
  if(mode==2)model%random_state=-1
  model%gamma=.5_dp;model%degree=1.5_dp;model%coef0=1
  select case(kernel)
  case(0);model%kernel='rbf'
  case(1);model%kernel='poly'
  case(2);model%kernel='cosine'
  case(3);model%kernel='callable';model%gamma=-1;model%degree=3;model%coef0=1;model%kernel_callback=>callback
  end select
  do stage=1,2
    storage=first;if(stage==2)storage=second
    if(stage==1)then
      design=x
    else
      design=x(n:1:-1,:)
    end if
    if(storage/=0)s=encode(design,storage)
    if(mod(method+stage,2)==0)then
      if(storage==0)then
        if(mode==0)then
          z=model%fit_transform(design)
        else
          z=model%fit_transform(design,random_state=rng)
        end if
      else
        if(mode==0)then
          z=model%fit_transform(s)
        else
          z=model%fit_transform(s,random_state=rng)
        end if
      end if
    else
      if(storage==0)then
        if(mode==0)then
          call model%fit(design)
        else
          call model%fit(design,random_state=rng)
        end if
        z=model%transform(design)
      else
        if(mode==0)then
          call model%fit(s)
        else
          call model%fit(s,random_state=rng)
        end if
        z=model%transform(s)
      end if
    end if
    if(storage==0)then
      t=encode(q,1);query=model%transform(t)
    else
      query=model%transform(q)
    end if
    print *,'STAGE',stage
    write(*,*)model%component_indices_
    call emit(model%normalization_);call emit(z);call emit(query)
    write(*,*)model%n_features_in_,merge(1,0,allocated(model%components_csr_)),merge(1,0,allocated(model%components_))
    probe=rng
    do j=1,4;normals(j)=probe%normal();end do
    do j=1,4;uniforms(j)=probe%uniform();end do
    do j=1,4;raw(j)=probe%raw_uint32();end do
    write(*,'(*(ES26.17E3,1X))')normals
    write(*,'(*(ES26.17E3,1X))')uniforms
    write(*,*)raw
  end do
contains
  subroutine emit(a)
    real(dp),intent(in)::a(:,:)
    write(*,*)size(a,1),size(a,2)
    write(*,'(*(ES26.17E3,1X))')reshape(a,[size(a)])
  end subroutine
  function encode(a,kind)result(out)
    real(dp),intent(in)::a(:,:)
    integer,intent(in)::kind
    type(csr_matrix)::out
    real(dp),allocatable::data(:)
    integer,allocatable::ptr(:),cols(:)
    integer::i,j,pos,n,p
    if(kind==1)then
      out=csr_from_dense(a);return
    end if
    n=size(a,1);p=size(a,2);allocate(ptr(n+1),cols(3*n*p),data(3*n*p));pos=1
    do i=1,n
      ptr(i)=pos
      do j=p,1,-1
        cols(pos:pos+2)=j;data(pos:pos+2)=[.25_dp*a(i,j),.75_dp*a(i,j),0._dp];pos=pos+3
      end do
    end do
    ptr(n+1)=pos;out=csr_from_arrays(n,p,ptr,cols,data)
  end function
  function callback(a,b)result(value)
    real(dp),intent(in)::a(:),b(:)
    real(dp)::value
    value=exp(-.3_dp*sum((a-b)**2))
  end function
end program
