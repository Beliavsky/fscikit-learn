program reference_nmf_random_state
  use sklearn_common,only:dp
  use sklearn_decomposition,only:nmf,non_negative_factorization
  use sklearn_sparse,only:csr_matrix
  use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  type(nmf)::model
  type(csr_matrix)::rows
  type(legacy_random_state),target::rng
  real(dp),allocatable::x(:,:),q(:,:),w0(:,:),h0(:,:),w(:,:),h(:,:),z(:,:)
  real(dp)::beta,normal,uniform
  integer::n,p,k,m,storage,route,solver,shuffle,borrowed,cache,iteration,i,nnz,nt
  integer(int64)::seed,bits
  character(8)::method
  character(8),parameter::solvers(2)=[character(8)::'cd','mu']
  read(*,*)n,p,k,m,storage,route,solver,beta,shuffle,borrowed,cache,seed
  read(*,*)method
  if(storage==0)then
    allocate(x(n,p));read(*,*)x
  else
    rows%n_rows=n;rows%n_cols=p;read(*,*)nnz
    allocate(rows%indptr(n+1),rows%indices(nnz),rows%data(nnz))
    read(*,*)rows%indptr;read(*,*)rows%indices;read(*,*)rows%data
  end if
  allocate(q(m,p),w0(n,k),h0(k,p));read(*,*)q;read(*,*)w0;read(*,*)h0
  call seed_legacy_uint32(rng,seed)
  if(cache/=0)normal=rng%normal()
  model%n_components=k;model%solver=solvers(solver+1);model%beta_loss=beta;model%init=method
  model%max_iter=4;model%tol=0;model%alpha_w=.01_dp;model%alpha_h=.02_dp;model%l1_ratio=.3_dp
  model%shuffle=shuffle/=0;model%random_state=7
  if(borrowed/=0)model%random_state=-1
  do iteration=1,3
    if(route==0)then
      if(storage==0)then
        w=model%fit_transform(x,w0,h0,random_state=stream())
      else
        w=model%fit_transform(rows,w0,h0,random_state=stream())
      end if
      h=model%components_;nt=model%n_iter_
    else if(route==1)then
      if(storage==0)then
        call model%fit(x,w0,h0,random_state=stream())
      else
        call model%fit(rows,w0,h0,random_state=stream())
      end if
      if(allocated(w))deallocate(w)
      allocate(w(n,0));h=model%components_;nt=model%n_iter_
    else
      call factor()
      model%components_=h;model%n_components_=size(h,1);model%n_features_in_=p;model%n_iter_=nt
    end if
    z=model%transform(q,random_state=stream())
    call emit(w);call emit(h);call emit(z);call emit(model%inverse_transform(z))
    call vector(real([nt,model%n_components_,model%n_features_in_],dp))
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
    if(storage==0)then
      if(borrowed/=0)then
        call non_negative_factorization(x,w,h,nt,n_components=k,w0=w0,h0=h0,init=method, &
          update_h=route/=3,solver=solvers(solver+1),beta_loss=beta,tol=0._dp,max_iter=4, &
          alpha_w=.01_dp,alpha_h=.02_dp,l1_ratio=.3_dp,shuffle=shuffle/=0,random_state=rng)
      else
        call non_negative_factorization(x,w,h,nt,n_components=k,w0=w0,h0=h0,init=method, &
          update_h=route/=3,solver=solvers(solver+1),beta_loss=beta,tol=0._dp,max_iter=4, &
          alpha_w=.01_dp,alpha_h=.02_dp,l1_ratio=.3_dp,shuffle=shuffle/=0,random_state=7)
      end if
    else
      if(borrowed/=0)then
        call non_negative_factorization(rows,w,h,nt,n_components=k,w0=w0,h0=h0,init=method, &
          update_h=route/=3,solver=solvers(solver+1),beta_loss=beta,tol=0._dp,max_iter=4, &
          alpha_w=.01_dp,alpha_h=.02_dp,l1_ratio=.3_dp,shuffle=shuffle/=0,random_state=rng)
      else
        call non_negative_factorization(rows,w,h,nt,n_components=k,w0=w0,h0=h0,init=method, &
          update_h=route/=3,solver=solvers(solver+1),beta_loss=beta,tol=0._dp,max_iter=4, &
          alpha_w=.01_dp,alpha_h=.02_dp,l1_ratio=.3_dp,shuffle=shuffle/=0,random_state=7)
      end if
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
