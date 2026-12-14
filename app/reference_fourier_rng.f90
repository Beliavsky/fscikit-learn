program reference_fourier_rng
  use sklearn_kernel_approximation,only:rbf_sampler,skewed_chi2_sampler
  use sklearn_common,only:dp
  use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  type(rbf_sampler)::rbf
  type(skewed_chi2_sampler)::skewed
  type(legacy_random_state)::rng,probe
  type(csr_matrix)::s,t
  real(dp),allocatable::x(:,:),q(:,:),a(:,:),z(:,:),query(:,:)
  real(dp)::normals(4),uniforms(4),discard,gamma_
  integer(int64)::seed,raw(4)
  integer::n,p,m,k,pair,mode,warm,first,second,scaled,method,stage,kind,storage,i,j
  read(*,*)n,p,m,k,pair,seed,mode,warm,first,second,scaled,method
  allocate(x(n,p),q(m,p))
  do i=1,n;read(*,*)x(i,:);end do
  do i=1,m;read(*,*)q(i,:);end do
  call seed_legacy_uint32(rng,seed)
  do i=1,warm;discard=rng%normal();end do
  rbf%random_state=seed;skewed%random_state=seed
  if(mode==2)then
    rbf%random_state=-1;skewed%random_state=-1
  end if
  rbf%gamma=.7_dp;rbf%gamma_scale=scaled==1
  do stage=1,2
    select case(pair)
    case(0);kind=0
    case(1);kind=1
    case(2);kind=stage-1
    case(3);kind=2-stage
    end select
    storage=first;if(stage==2)storage=second
    if(stage==1)then
      a=x
    else
      a=x(n:1:-1,:)
    end if
    if(kind==0)then
      rbf%n_components=k+stage-1
      if(storage/=0)s=encode(a,storage)
      if(mod(method+stage,2)==0)then
        if(storage==0)then
          if(mode==0)then
            z=rbf%fit_transform(a)
          else
            z=rbf%fit_transform(a,random_state=rng)
          end if
        else
          if(mode==0)then
            z=rbf%fit_transform(s)
          else
            z=rbf%fit_transform(s,random_state=rng)
          end if
        end if
      else
        if(storage==0)then
          if(mode==0)then
            call rbf%fit(a)
          else
            call rbf%fit(a,random_state=rng)
          end if
          z=rbf%transform(a)
        else
          if(mode==0)then
            call rbf%fit(s)
          else
            call rbf%fit(s,random_state=rng)
          end if
          z=rbf%transform(s)
        end if
      end if
      if(storage==0)then
        t=encode(q,1);query=rbf%transform(t)
      else
        query=rbf%transform(q)
      end if
      gamma_=rbf%gamma_
    else
      skewed%n_components=k+stage-1
      if(mod(method+stage,2)==0)then
        if(mode==0)then
          z=skewed%fit_transform(a)
        else
          z=skewed%fit_transform(a,random_state=rng)
        end if
      else
        if(mode==0)then
          call skewed%fit(a)
        else
          call skewed%fit(a,random_state=rng)
        end if
        z=skewed%transform(a)
      end if
      query=skewed%transform(q);gamma_=0
    end if
    print *,'STAGE',stage
    if(kind==0)then
      call emit(rbf%random_weights_);call emit(reshape(rbf%random_offset_,[1,size(rbf%random_offset_)]))
    else
      call emit(skewed%random_weights_);call emit(reshape(skewed%random_offset_,[1,size(skewed%random_offset_)]))
    end if
    call emit(z);call emit(query)
    write(*,'(*(ES26.17E3,1X))')real(p,dp),real(kind,dp),real(k+stage-1,dp),gamma_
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
end program
