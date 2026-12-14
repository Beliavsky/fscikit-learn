program reference_count_sketch_state
  use sklearn_common,only:dp
  use sklearn_polynomial_count_sketch,only:polynomial_count_sketch
  use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  use sklearn_csc,only:csc_matrix,csc_from_dense,csc_from_arrays
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
  implicit none
  type(polynomial_count_sketch)::model
  type(legacy_random_state)::rng,probe
  real(dp),allocatable::x(:,:),q(:,:),a(:,:),z(:,:),query(:,:)
  real(dp)::gamma,coef0,normals(4),uniforms(4),discard
  integer(int64)::seed,raw(4)
  integer::n,p,m,degree,k,mode,warm,first,second,method,stage,storage,j
  read(*,*)n,p,m,degree,k,seed,mode,warm,first,second,method
  read(*,*)gamma,coef0
  allocate(x(n,p),q(m,p))
  do j=1,n;read(*,*)x(j,:);end do
  do j=1,m;read(*,*)q(j,:);end do
  call seed_legacy_uint32(rng,seed)
  do j=1,warm;discard=rng%normal();end do
  model%random_state=seed;if(mode==2)model%random_state=-1
  model%gamma=gamma;model%coef0=coef0
  do stage=1,2
    model%degree=degree+stage-1;model%n_components=k+stage-1
    storage=first;if(stage==2)storage=second
    if(stage==1)then
      a=x
    else
      a=x(n:1:-1,:)
    end if
    z=fit_data(a,storage,mod(method+stage,2)==0)
    query=transform_data(q,mod(storage+2,6))
    print *,'STAGE',stage
    call emit(real(model%index_hash_,dp));call emit(real(model%bit_hash_,dp));call emit(z);call emit(query)
    write(*,*)model%n_features_in_,model%n_features_out_
    probe=rng
    do j=1,4;normals(j)=probe%normal();end do
    do j=1,4;uniforms(j)=probe%uniform();end do
    do j=1,4;raw(j)=probe%raw_uint32();end do
    write(*,'(*(ES26.17E3,1X))')normals
    write(*,'(*(ES26.17E3,1X))')uniforms
    write(*,*)raw
  end do
contains
  function fit_data(a,storage,combined)result(z)
    real(dp),intent(in)::a(:,:)
    integer,intent(in)::storage
    logical,intent(in)::combined
    real(dp),allocatable::z(:,:)
    type(csr_matrix)::rows
    type(csc_matrix)::columns
    select case(storage)
    case(0)
      if(combined)then
        if(mode==0)then
          z=model%fit_transform(a)
        else
          z=model%fit_transform(a,random_state=rng)
        end if
      else
        if(mode==0)then
          call model%fit(a)
        else
          call model%fit(a,random_state=rng)
        end if
        z=model%transform(a)
      end if
    case(1,2)
      rows=encode_csr(a,storage)
      if(combined)then
        if(mode==0)then
          z=model%fit_transform(rows)
        else
          z=model%fit_transform(rows,random_state=rng)
        end if
      else
        if(mode==0)then
          call model%fit(rows)
        else
          call model%fit(rows,random_state=rng)
        end if
        z=model%transform(rows)
      end if
    case default
      columns=encode_csc(a,storage)
      if(combined)then
        if(mode==0)then
          z=model%fit_transform(columns)
        else
          z=model%fit_transform(columns,random_state=rng)
        end if
      else
        if(mode==0)then
          call model%fit(columns)
        else
          call model%fit(columns,random_state=rng)
        end if
        z=model%transform(columns)
      end if
    end select
  end function
  function transform_data(a,storage)result(z)
    real(dp),intent(in)::a(:,:)
    integer,intent(in)::storage
    real(dp),allocatable::z(:,:)
    select case(storage)
    case(0);z=model%transform(a)
    case(1,2);z=model%transform(encode_csr(a,storage))
    case default;z=model%transform(encode_csc(a,storage))
    end select
  end function
  function encode_csr(a,storage)result(s)
    real(dp),intent(in)::a(:,:)
    integer,intent(in)::storage
    type(csr_matrix)::s
    real(dp),allocatable::data(:)
    integer,allocatable::ptr(:),cols(:)
    integer::i,j,pos,n,p
    if(storage==1)then
      s=csr_from_dense(a);return
    end if
    n=size(a,1);p=size(a,2);allocate(ptr(n+1),cols(3*n*p),data(3*n*p));pos=1
    do i=1,n
      ptr(i)=pos
      do j=p,1,-1
        cols(pos:pos+2)=j;data(pos:pos+2)=[.25_dp*a(i,j),.75_dp*a(i,j),0._dp];pos=pos+3
      end do
    end do
    ptr(n+1)=pos;s=csr_from_arrays(n,p,ptr,cols,data)
  end function
  function encode_csc(a,storage)result(s)
    real(dp),intent(in)::a(:,:)
    integer,intent(in)::storage
    type(csc_matrix)::s
    real(dp),allocatable::data(:)
    integer,allocatable::ptr(:),rows(:)
    integer::i,j,pos,n,p
    if(storage==3)then
      s=csc_from_dense(a);return
    end if
    n=size(a,1);p=size(a,2);allocate(ptr(p+1),rows(3*n*p),data(3*n*p));pos=1
    do j=1,p
      ptr(j)=pos
      do i=n,1,-1
        rows(pos:pos+2)=i;data(pos:pos+2)=[.25_dp*a(i,j),.75_dp*a(i,j),0._dp];pos=pos+3
      end do
    end do
    ptr(p+1)=pos
    if(storage==5)then
      rows=[rows,1];data=[data,ieee_value(0._dp,ieee_quiet_nan)]
    end if
    s=csc_from_arrays(n,p,ptr,rows,data)
  end function
  subroutine emit(a)
    real(dp),intent(in)::a(:,:)
    write(*,*)size(a,1),size(a,2)
    write(*,'(*(ES26.17E3,1X))')reshape(a,[size(a)])
  end subroutine
end program
