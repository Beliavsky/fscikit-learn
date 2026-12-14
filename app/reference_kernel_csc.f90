program reference_kernel_csc
  use sklearn_kernel_approximation,only:rbf_sampler,nystroem,additive_chi2_sampler
  use sklearn_common,only:dp
  use sklearn_sparse,only:csr_matrix
  use sklearn_csc,only:csc_matrix,csc_from_dense,csc_from_arrays,csr_from_csc
  use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  type(rbf_sampler)::r
  type(nystroem)::ny
  type(additive_chi2_sampler)::add
  type(csc_matrix)::cx,cq
  type(csr_matrix)::rows,queries,out,queryout
  type(legacy_random_state)::rng,probe
  real(dp),allocatable::x(:,:),q(:,:),design(:,:),z(:,:),query(:,:),basis(:,:)
  character(:),allocatable::names(:)
  integer::kind,n,p,m,k,mode,warm,storage,scaled,kernel,route,stage,j,method
  integer(int64)::seed,raw(4)
  real(dp)::interval,discard,normals(4),uniforms(4)
  character(16),parameter::kernels(8)=[character(16)::'rbf','linear','polynomial','cosine','laplacian','sigmoid','chi2','additive_chi2']
  read(*,*)kind,n,p,m,k,seed,mode,warm,storage,scaled,kernel,method,interval
  allocate(x(n,p),q(m,p))
  do j=1,n;read(*,*)x(j,:);end do
  do j=1,m;read(*,*)q(j,:);end do
  do route=0,1
    r=rbf_sampler();ny=nystroem();add=additive_chi2_sampler()
    r%random_state=seed;ny%random_state=seed
    if(mode==1)then
      r%random_state=-1;ny%random_state=-1
    end if
    r%gamma_scale=scaled==1;r%gamma=.7_dp
    ny%kernel=kernels(kernel);ny%gamma=.7_dp;ny%degree=2.5_dp;ny%coef0=1
    add%sample_interval=interval
    call seed_legacy_uint32(rng,seed)
    do j=1,warm;discard=rng%normal();end do
    do stage=1,2
      design=x;if(stage==2)design=x(n:1:-1,:)
      cx=encode(design,mod(storage+stage-1,3));cq=encode(q,mod(storage+stage,3))
      rows=csr_from_csc(cx);queries=csr_from_csc(cq)
      r%n_components=k+stage-1;ny%n_components=k+stage-1;add%sample_steps=k+stage-1
      print *,'BEGIN',route,stage
      select case(kind)
      case(0)
        if(route==0)then
          if(mode==0)then
            if(mod(method+stage,2)==0)then
              z=r%fit_transform(rows)
            else
              call r%fit(rows);z=r%transform(rows)
            end if
          else
            if(mod(method+stage,2)==0)then
              z=r%fit_transform(rows,random_state=rng)
            else
              call r%fit(rows,random_state=rng);z=r%transform(rows)
            end if
          end if
          query=r%transform(queries)
        else
          if(mode==0)then
            if(mod(method+stage,2)==0)then
              z=r%fit_transform(cx)
            else
              call r%fit(cx);z=r%transform(cx)
            end if
          else
            if(mod(method+stage,2)==0)then
              z=r%fit_transform(cx,random_state=rng)
            else
              call r%fit(cx,random_state=rng);z=r%transform(cx)
            end if
          end if
          query=r%transform(cq)
        end if
        call emit('weights',r%random_weights_);call emit('offset',reshape(r%random_offset_,[1,size(r%random_offset_)]))
        call emit('metadata',reshape([real(r%n_features_in_,dp),real(size(z,2),dp),r%gamma_],[1,3]))
        names=r%get_feature_names_out()
      case(1)
        if(route==0)then
          if(mode==0)then
            if(mod(method+stage,2)==0)then
              z=ny%fit_transform(rows)
            else
              call ny%fit(rows);z=ny%transform(rows)
            end if
          else
            if(mod(method+stage,2)==0)then
              z=ny%fit_transform(rows,random_state=rng)
            else
              call ny%fit(rows,random_state=rng);z=ny%transform(rows)
            end if
          end if
          query=ny%transform(queries)
        else
          if(mode==0)then
            if(mod(method+stage,2)==0)then
              z=ny%fit_transform(cx)
            else
              call ny%fit(cx);z=ny%transform(cx)
            end if
          else
            if(mod(method+stage,2)==0)then
              z=ny%fit_transform(cx,random_state=rng)
            else
              call ny%fit(cx,random_state=rng);z=ny%transform(cx)
            end if
          end if
          query=ny%transform(cq)
        end if
        call emit('normalization',ny%normalization_);basis=ny%components_csr_%to_dense();call emit('components',basis)
        call emit('indices',reshape(real(ny%component_indices_,dp),[1,size(ny%component_indices_)]))
        call emit('metadata',reshape(real([ny%n_features_in_,size(z,2)],dp),[1,2]))
        names=ny%get_feature_names_out()
      case(2)
        if(route==0)then
          if(mod(method+stage,2)==0)then
            out=add%fit_transform(rows)
          else
            call add%fit(rows);out=add%transform(rows)
          end if
          queryout=add%transform(queries)
        else
          if(mod(method+stage,2)==0)then
            out=add%fit_transform(cx)
          else
            call add%fit(cx);out=add%transform(cx)
          end if
          queryout=add%transform(cq)
        end if
        z=out%to_dense();query=queryout%to_dense()
        call emit_sparse('train',out);call emit_sparse('query',queryout)
        call emit('metadata',reshape(real([add%n_features_in_,out%n_cols],dp),[1,2]))
        names=add%get_feature_names_out()
      end select
      call emit('train',z);call emit('query',query)
      do j=1,size(names);print '(a)','NAME '//trim(names(j));end do
      probe=rng
      do j=1,4;normals(j)=probe%normal();end do
      do j=1,4;uniforms(j)=probe%uniform();end do
      do j=1,4;raw(j)=probe%raw_uint32();end do
      call emit('normal',reshape(normals,[1,4]));call emit('uniform',reshape(uniforms,[1,4]))
      call emit('raw',reshape(real(raw,dp),[1,4]))
      print *,'END'
    end do
  end do
contains
  subroutine emit(field,a)
    character(*),intent(in)::field
    real(dp),intent(in)::a(:,:)
    print *,field,size(a,1),size(a,2)
    write(*,'(*(ES26.17E3,1X))')reshape(a,[size(a)])
  end subroutine
  subroutine emit_sparse(field,a)
    character(*),intent(in)::field
    type(csr_matrix),intent(in)::a
    call emit(field//'_ptr',reshape(real(a%indptr,dp),[1,size(a%indptr)]))
    call emit(field//'_cols',reshape(real(a%indices,dp),[1,size(a%indices)]))
    call emit(field//'_data',reshape(a%data,[1,size(a%data)]))
  end subroutine
  function encode(a,storage)result(s)
    use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
    real(dp),intent(in)::a(:,:)
    integer,intent(in)::storage
    type(csc_matrix)::s
    integer,allocatable::ptr(:),rows(:)
    real(dp),allocatable::data(:)
    integer::n,p,pos,i,j,padding
    if(storage==0)then
      s=csc_from_dense(a);return
    end if
    n=size(a,1);p=size(a,2);padding=0;if(storage==2)padding=2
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
