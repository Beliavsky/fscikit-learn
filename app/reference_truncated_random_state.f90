program reference_truncated_random_state
  use sklearn_common,only:dp
  use sklearn_decomposition,only:truncated_svd
  use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_csc,only:csc_matrix,csc_from_dense
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  type(truncated_svd)::model
  type(legacy_random_state),target::rng
  type(csr_matrix)::rows,original_rows
  type(csc_matrix)::cols,original_cols
  real(dp),allocatable::x(:,:),q(:,:),z(:,:)
  integer::n,p,k,m,storage,solver,power,extra,norm,borrowed,cache,operation,iteration,i,nnz,unchanged
  integer(int64)::seed,bits
  real(dp)::tol,normal,uniform
  character(16),parameter::algorithms(2)=[character(16)::'randomized','arpack']
  character(8),parameter::norms(4)=[character(8)::'auto','none','LU','QR']
  read(*,*)n,p,k,m,storage,solver,power,extra,norm,borrowed,cache,seed,operation,tol
  if(storage==0)then
    allocate(x(n,p));read(*,*)x
  else
    read(*,*)nnz
    if(storage==1)then
      rows%n_rows=n;rows%n_cols=p
      allocate(rows%indptr(n+1),rows%indices(nnz),rows%data(nnz))
      read(*,*)rows%indptr;read(*,*)rows%indices;read(*,*)rows%data
      original_rows=rows
    else
      cols%n_rows=n;cols%n_cols=p
      allocate(cols%indptr(p+1),cols%indices(nnz),cols%data(nnz))
      read(*,*)cols%indptr;read(*,*)cols%indices;read(*,*)cols%data
      original_cols=cols
    end if
  end if
  allocate(q(m,p));read(*,*)q
  call seed_legacy_uint32(rng,seed)
  if(cache/=0)normal=rng%normal()
  model%n_components=k;model%algorithm=algorithms(solver+1);model%n_iter=power
  model%n_oversamples=extra;model%power_iteration_normalizer=norms(norm+1);model%tol=tol
  model%random_state=7
  if(borrowed/=0)model%random_state=-1
  do iteration=1,3
    if(mod(iteration+operation,2)==0)then
      select case(storage)
      case(0);z=model%fit_transform(x,random_state=stream())
      case(1);z=model%fit_transform(rows,random_state=stream())
      case(2);z=model%fit_transform(cols,random_state=stream())
      end select
    else
      select case(storage)
      case(0);call model%fit(x,random_state=stream());z=model%transform(x)
      case(1);call model%fit(rows,random_state=stream());z=model%transform(rows)
      case(2);call model%fit(cols,random_state=stream());z=model%transform(cols)
      end select
    end if
    call emit(model%components_);call vector(model%singular_values_)
    call vector(model%explained_variance_);call vector(model%explained_variance_ratio_)
    call emit(z);call emit(model%transform(q));call emit(model%transform(csr_from_dense(q)))
    call emit(model%transform(csc_from_dense(q)));call emit(model%inverse_transform(model%transform(q)))
    unchanged=1
    if(storage==1)unchanged=merge(1,0,all(rows%data==original_rows%data).and. &
      all(rows%indices==original_rows%indices).and.all(rows%indptr==original_rows%indptr))
    if(storage==2)unchanged=merge(1,0,all(cols%data==original_cols%data).and. &
      all(cols%indices==original_cols%indices).and.all(cols%indptr==original_cols%indptr))
    call vector(real([model%n_components,model%n_components_,model%n_features_in_,unchanged],dp))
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
  subroutine vector(a)
    real(dp),intent(in)::a(:)
    print *,size(a);print '(*(es26.17e3,1x))',a
  end subroutine
  subroutine emit(a)
    real(dp),intent(in)::a(:,:)
    print *,shape(a);print '(*(es26.17e3,1x))',reshape(a,[size(a)])
  end subroutine
end program
