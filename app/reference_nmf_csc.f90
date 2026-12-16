program reference_nmf_csc
  use sklearn_common,only:dp
  use sklearn_decomposition,only:nmf,non_negative_factorization
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_csc,only:csc_matrix,csc_from_dense
  use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  type(nmf)::model
  type(csc_matrix)::cols,before
  type(csr_matrix)::query_rows,original_query_rows
  type(csc_matrix)::query_cols,original_query_cols
  type(legacy_random_state),target::rng
  real(dp),allocatable::x(:,:),q(:,:),w0(:,:),h0(:,:),w(:,:),h(:,:),z(:,:)
  real(dp)::beta,normal,uniform,tolerance
  integer::n,p,k,m,storage,route,solver,shuffle,borrowed,cache,iteration,i,nnz,nt,query_storage,unchanged,steps
  integer(int64)::seed,bits
  character(8)::method
  character(8),parameter::solvers(2)=[character(8)::'cd','mu']
  read(*,*)n,p,k,m,storage,route,solver,beta,shuffle,borrowed,cache,seed,query_storage,steps,tolerance
  read(*,*)method
  cols%n_rows=n;cols%n_cols=p;read(*,*)nnz
  allocate(cols%indptr(p+1),cols%indices(nnz),cols%data(nnz))
  read(*,*)cols%indptr;read(*,*)cols%indices;read(*,*)cols%data;before=cols
  allocate(q(m,p),w0(n,k),h0(k,p))
  if(query_storage==0)then
    read(*,*)q
  else
    read(*,*)nnz
    if(query_storage==1)then
      query_rows%n_rows=m;query_rows%n_cols=p
      allocate(query_rows%indptr(m+1),query_rows%indices(nnz),query_rows%data(nnz))
      read(*,*)query_rows%indptr;read(*,*)query_rows%indices;read(*,*)query_rows%data;original_query_rows=query_rows
    else
      query_cols%n_rows=m;query_cols%n_cols=p
      allocate(query_cols%indptr(p+1),query_cols%indices(nnz),query_cols%data(nnz))
      read(*,*)query_cols%indptr;read(*,*)query_cols%indices;read(*,*)query_cols%data;original_query_cols=query_cols
    end if
  end if
  read(*,*)w0;read(*,*)h0
  call seed_legacy_uint32(rng,seed)
  if(cache/=0)normal=rng%normal()
  model%n_components=k;model%solver=solvers(solver+1);model%beta_loss=beta;model%init=method
  model%max_iter=steps;model%tol=tolerance;model%alpha_w=.01_dp;model%alpha_h=.02_dp;model%l1_ratio=.3_dp
  model%shuffle=shuffle/=0;model%random_state=7
  if(borrowed/=0)model%random_state=-1
  do iteration=1,3
    print '(a)','nmf_stage fit'
    if(route==0)then
      w=model%fit_transform(cols,w0,h0,random_state=stream())
      h=model%components_;nt=model%n_iter_
    else if(route==1)then
      call model%fit(cols,w0,h0,random_state=stream())
      if(allocated(w))deallocate(w)
      allocate(w(n,0));h=model%components_;nt=model%n_iter_
    else
      call factor()
      model%components_=h;model%n_components_=size(h,1);model%n_features_in_=p;model%n_iter_=nt
    end if
    print '(a)','nmf_stage query'
    select case(query_storage)
    case(0);z=model%transform(q,random_state=stream())
    case(1);z=model%transform(query_rows,random_state=stream())
    case(2);z=model%transform(query_cols,random_state=stream())
    end select
    call emit(w);call emit(h);call emit(z);call emit(model%inverse_transform(z))
    if(route<2)then
      call vector([model%reconstruction_err_])
    else
      call vector([real(dp)::])
    end if
    unchanged=merge(1,0,all(cols%indptr==before%indptr).and.all(cols%indices==before%indices).and. &
      all(cols%data==before%data))
    if(query_storage==1)then
      if(.not.(all(query_rows%indptr==original_query_rows%indptr).and. &
        all(query_rows%indices==original_query_rows%indices).and. &
        all(query_rows%data==original_query_rows%data)))unchanged=0
    else if(query_storage==2)then
      if(.not.(all(query_cols%indptr==original_query_cols%indptr).and. &
        all(query_cols%indices==original_query_cols%indices).and. &
        all(query_cols%data==original_query_cols%data)))unchanged=0
    end if
    call vector(real([nt,model%n_components_,model%n_features_in_,unchanged],dp))
    do i=1,3
      normal=rng%normal();uniform=rng%uniform();bits=rng%raw_uint32()
      call vector([normal,uniform,real(bits,dp)])
    end do
  end do
contains
  function stream()result(ptr)
    type(legacy_random_state),pointer::ptr
    ptr=>null();if(borrowed/=0)ptr=>rng
  end function
  subroutine factor()
    if(borrowed/=0)then
      call non_negative_factorization(cols,w,h,nt,n_components=k,w0=w0,h0=h0,init=method, &
        update_h=route/=3,solver=solvers(solver+1),beta_loss=beta,tol=tolerance,max_iter=steps, &
        alpha_w=.01_dp,alpha_h=.02_dp,l1_ratio=.3_dp,shuffle=shuffle/=0,random_state=rng)
    else
      call non_negative_factorization(cols,w,h,nt,n_components=k,w0=w0,h0=h0,init=method, &
        update_h=route/=3,solver=solvers(solver+1),beta_loss=beta,tol=tolerance,max_iter=steps, &
        alpha_w=.01_dp,alpha_h=.02_dp,l1_ratio=.3_dp,shuffle=shuffle/=0,random_state=7)
    end if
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
