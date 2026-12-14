program reference_projection_csc
  use sklearn_random_projection,only:gaussian_random_projection,sparse_random_projection
  use sklearn_common,only:dp
  use sklearn_feature_storage,only:composition_matrix
  use sklearn_sparse,only:csr_matrix
  use sklearn_csc,only:csc_matrix,csc_from_dense,csc_from_arrays
  use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  type(gaussian_random_projection),target::gaussian
  type(sparse_random_projection),target::sparse
  class(gaussian_random_projection),pointer::model
  type(legacy_random_state)::rng,probe
  type(csc_matrix)::rows
  type(csr_matrix)::projected
  type(composition_matrix)::mixed
  real(dp),allocatable::x(:,:),q(:,:),a(:,:),z(:,:),query(:,:),back(:,:),components(:,:)
  real(dp)::density,normals(4),uniforms(4),discard
  integer(int64)::seed,raw(4)
  integer::n,p,m,k,pair,mode,warm,first,second,stored,cache,method,stage,kind,storage,j,path
  read(*,*)n,p,m,k,pair,seed,mode,warm,first,second,stored,cache,method
  read(*,*)density
  allocate(x(n,p),q(m,p))
  do j=1,n;read(*,*)x(j,:);end do
  do j=1,m;read(*,*)q(j,:);end do
  call seed_legacy_uint32(rng,seed)
  do j=1,warm;discard=rng%normal();end do
  gaussian%random_state=seed;sparse%random_state=seed
  if(mode==2)then
    gaussian%random_state=-1;sparse%random_state=-1
  end if
  gaussian%eps=.9_dp;sparse%eps=.9_dp
  gaussian%compute_inverse_components=cache==1;sparse%compute_inverse_components=cache==1
  sparse%density=density;sparse%store_sparse_components=stored==1
  do stage=1,2
    kind=0
    select case(pair)
    case(1);kind=1
    case(2);kind=stage-1
    case(3);kind=2-stage
    end select
    if(kind==0)then
      model=>gaussian
    else
      model=>sparse
    end if
    model%n_components=k;if(k/=0)model%n_components=k+stage-1
    storage=first;if(stage==2)storage=second
    if(stage==1)then
      a=x
    else
      a=x(n:1:-1,:)
    end if
    if(storage/=0)rows=encode(a,storage)
    path=mod(method+stage,4)
    if(path==3.and.(kind==0.or.storage==0))path=1
    if(path==0)then
      if(storage==0)then
        if(mode==0)then
          call model%fit(a)
        else
          call model%fit(a,random_state=rng)
        end if
        z=model%transform(a)
      else
        if(mode==0)then
          call model%fit(rows)
        else
          call model%fit(rows,random_state=rng)
        end if
        z=model%transform(rows)
      end if
    else if(path==1)then
      if(storage==0)then
        if(mode==0)then
          z=model%fit_transform(a)
        else
          z=model%fit_transform(a,random_state=rng)
        end if
      else
        if(mode==0)then
          z=model%fit_transform(rows)
        else
          z=model%fit_transform(rows,random_state=rng)
        end if
      end if
    else if(path==2)then
      if(storage==0)then
        if(mode==0)then
          mixed=model%fit_transform_mixed(a)
        else
          mixed=model%fit_transform_mixed(a,random_state=rng)
        end if
      else
        if(mode==0)then
          mixed=model%fit_transform_mixed(rows)
        else
          mixed=model%fit_transform_mixed(rows,random_state=rng)
        end if
      end if
      z=mixed%to_dense()
    else
      if(mode==0)then
        projected=sparse%fit_transform_sparse(rows)
      else
        projected=sparse%fit_transform_sparse(rows,random_state=rng)
      end if
      z=projected%to_dense()
    end if
    if(storage==0)then
      query=model%transform(encode(q,1))
    else
      query=model%transform(q)
    end if
    back=model%inverse_transform(encode(query,merge(2,1,storage==2)))
    if(kind==1.and.stored==1)then
      components=sparse%components_csr_%to_dense()
    else
      components=model%components_
    end if
    print *,'STAGE',stage
    call emit(components);call emit(z);call emit(query);call emit(back)
    if(kind==1.and.stored==1)then
      call emit(reshape(real(sparse%components_csr_%indptr,dp),[1,size(sparse%components_csr_%indptr)]))
      call emit(reshape(real(sparse%components_csr_%indices,dp),[1,size(sparse%components_csr_%indices)]))
      call emit(reshape(sparse%components_csr_%data,[1,size(sparse%components_csr_%data)]))
    else
      call emit(reshape([real(dp)::],[1,0]));call emit(reshape([real(dp)::],[1,0]));call emit(reshape([real(dp)::],[1,0]))
    end if
    write(*,*)model%n_components_,model%n_features_in_,merge(1,0,allocated(model%inverse_components_))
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
  function encode(a,storage)result(s)
    use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
    real(dp),intent(in)::a(:,:)
    integer,intent(in)::storage
    type(csc_matrix)::s
    real(dp),allocatable::data(:)
    integer,allocatable::ptr(:),rows(:)
    integer::i,j,pos,n,p,padding
    if(storage==1)then
      s=csc_from_dense(a);return
    end if
    n=size(a,1);p=size(a,2);padding=0;if(storage==3)padding=2
    allocate(ptr(p+1),rows(3*n*p+padding),data(3*n*p+padding));pos=1
    do j=1,p
      ptr(j)=pos
      do i=n,1,-1
        rows(pos:pos+2)=i;data(pos:pos+2)=[.25_dp*a(i,j),.75_dp*a(i,j),0._dp];pos=pos+3
      end do
    end do
    ptr(p+1)=pos
    if(padding>0)then
      rows(pos:)=1;data(pos:)=ieee_value(0._dp,ieee_quiet_nan)
    end if
    s=csc_from_arrays(n,p,ptr,rows,data)
  end function
end program
