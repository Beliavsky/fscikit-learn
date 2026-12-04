program reference_kernel_sparse_driver
  use sklearn_kernel_pca,only:kernel_pca
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  use sklearn_common,only:dp,require
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf
  implicit none
  type(kernel_pca)::model
  type(csr_matrix)::s,t
  real(dp),allocatable::x(:,:),q(:,:),z(:,:),projected(:,:)
  integer::n,p,m,kernel,solver,train_storage,query_storage,i,unit,out,ios,inverse
  logical::controls
  real(dp)::callback_scale=.4_dp,callback_power,callback_offset
  character(1024)::path
  character(16),parameter::names(9)=[character(16)::'linear','rbf','poly','cosine','precomputed','sigmoid', &
    'laplacian','additive_chi2','chi2']
  call get_command_argument(1,path);open(newunit=unit,file=trim(path),status='old')
  read(unit,*)n,p,m,model%n_components,kernel,solver,train_storage,query_storage
  allocate(x(n,p),q(m,p))
  do i=1,n
    read(unit,*)x(i,:)
  end do
  do i=1,m
    read(unit,*)q(i,:)
  end do
  model%gamma=.4_dp;model%degree=2;inverse=0
  ! Optional trailing controls retain the original reference-driver protocol.
  read(unit,*,iostat=ios)model%degree,model%gamma,model%coef0,model%alpha,inverse
  controls=ios==0
  if(controls)read(unit,*,iostat=ios)callback_scale
  close(unit)
  if(kernel>=9)then
    model%kernel='callable';model%kernel_function=>row_function
  else
    model%kernel=names(kernel+1)
  end if
  callback_power=model%degree;callback_offset=model%coef0
  model%random_state=42
  model%fit_inverse_transform=inverse/=0
  model%iterated_power=1;if(solver==1)model%eigen_solver='randomized'
  if(train_storage==0)then
    z=model%fit_transform(x)
  else
    s=csr_from_dense(x,store_zeros=.true.);if(train_storage==2)s=raw(x)
    z=model%fit_transform(s)
  end if
  if(query_storage==0)then
    projected=model%transform(q)
  else
    t=csr_from_dense(q,store_zeros=.true.);if(query_storage==2)t=raw(q)
    projected=model%transform(t)
  end if
  call get_command_argument(2,path);open(newunit=out,file=trim(path),status='replace')
  write(out,*)size(model%eigenvalues_)
  call vector(model%eigenvalues_);call vector(reshape(z,[size(z)]))
  call vector(reshape(projected,[size(projected)]))
  write(out,*)model%n_features_in_,model%n_samples_fit_,merge(1,0,model%sparse_fit_), &
    merge(1,0,allocated(model%x_fit_)),merge(1,0,allocated(model%x_fit_csr_))
  if(controls)then
    write(out,'(*(es26.17e3,1x))')model%degree,model%gamma_
    if(model%fit_inverse_transform)then
      projected=model%inverse_transform(projected)
      call vector(reshape(projected,[size(projected)]))
      call vector(reshape(model%dual_coef_,[size(model%dual_coef_)]))
    end if
  end if
  close(out)
contains
  function row_function(a,b)result(value)
    real(dp),intent(in)::a(:),b(:)
    real(dp)::value,den
    integer::j
    select case(kernel)
    case(9);value=dot_product(a,b)
    case(10);value=exp(-callback_scale*sum(abs(a-b)))
    case(11,12)
      call require(all(a>=0).and.all(b>=0),'callback requires nonnegative rows')
      value=0
      do j=1,size(a)
        den=a(j)+b(j)
        if(den/=0)value=value-(a(j)-b(j))**2/den
      end do
      if(kernel==11)value=exp(callback_scale*value)
    case(13);value=(callback_scale*dot_product(a,b)+callback_offset)**callback_power
    case(14);value=dot_product(a,b)+callback_offset
    case(15);value=dot_product(a,b)+callback_offset+callback_scale*(sum(a)-sum(b))
    case(16);value=ieee_value(0._dp,ieee_quiet_nan)
    case(17);value=ieee_value(0._dp,ieee_positive_inf)
    case(18);value=-dot_product(a,b)
    case(19,20)
      value=dot_product(a,b)+1
      if(a(1)>.9_dp)then
        value=ieee_value(0._dp,ieee_quiet_nan)
        if(kernel==20)value=ieee_value(0._dp,ieee_positive_inf)
      end if
    case default;call require(.false.,'unknown reference callback')
    end select
  end function
  function raw(a)result(matrix)
    real(dp),intent(in)::a(:,:)
    type(csr_matrix)::matrix
    integer::r,j,k,ptr(size(a,1)+1),cols(3*size(a))
    real(dp)::data(3*size(a))
    k=1;ptr(1)=1
    do r=1,size(a,1)
      do j=size(a,2),1,-1
        cols(k:k+2)=j;data(k:k+2)=[.6_dp*a(r,j),.4_dp*a(r,j),0._dp];k=k+3
      end do
      ptr(r+1)=k
    end do
    matrix=csr_from_arrays(size(a,1),size(a,2),ptr,cols,data)
  end function
  subroutine vector(a)
    real(dp),intent(in)::a(:)
    write(out,'(*(es26.17e3,1x))')a
  end subroutine
end program
