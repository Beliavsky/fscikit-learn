program test_kernel_callback
  use sklearn_common,only:dp,require
  use sklearn_kernel_pca,only:kernel_pca
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  implicit none
  type(kernel_pca)::model,copy
  type(csr_matrix)::s,before
  real(dp)::x(2,1),lambda,off,den,scale
  real(dp),allocatable::z(:,:),t(:,:),back(:,:)
  character(32)::arg
  x(:,1)=[0._dp,1._dp];scale=.5_dp
  s=csr_from_arrays(2,1,[1,3,5],[1,1,1,1],[0._dp,0._dp,.6_dp,.4_dp]);before=s
  call get_command_argument(1,arg)
  model%kernel='callable'
  if(arg=='missing')then
    call model%fit(x)
    error stop 'unassociated callback accepted'
  end if
  if(arg=='unknown_sparse')then
    model%kernel='laplacian';call model%fit(s)
    error stop 'unsupported named kernel accepted'
  end if
  model%kernel_function=>laplace
  model%n_components=1;model%gamma=99;model%degree=0;model%coef0=-2
  model%fit_inverse_transform=.true.;model%alpha=.2_dp
  z=model%fit_transform(x)
  if(index(arg,'cleared_')==1)then
    nullify(model%kernel_function)
    select case(trim(arg))
    case('cleared_dense');t=model%transform(x)
    case('cleared_csr');t=model%transform(s)
    case('cleared_inverse');t=model%inverse_transform(z)
    end select
    error stop 'cleared callback accepted'
  end if
  lambda=1-exp(-scale)
  call require(abs(model%eigenvalues_(1)-lambda)<1.e-14_dp,'callable analytic eigenvalue')
  call require(abs(z(1,1)+z(2,1))<1.e-14_dp,'callable centered two-point coordinates')
  call require(abs(z(1,1)**2-lambda/2)<1.e-14_dp,'callable analytic coordinate magnitude')
  t=model%transform(s)
  call require(maxval(abs(t-z))<1.e-14_dp,'dense callable fit with raw CSR query')
  back=model%inverse_transform(z)
  off=exp(-scale*abs(z(1,1)-z(2,1)));den=(1+model%alpha)**2-off**2
  call require(maxval(abs(model%dual_coef_(:,1)-[-off,1+model%alpha]/den))<1.e-14_dp, &
    'callable analytic inverse coefficients')
  call require(abs(back(1,1)-off*model%alpha/den)<1.e-14_dp,'callable inverse first point')
  call require(abs(back(2,1)-(1+model%alpha-off**2)/den)<1.e-14_dp,'callable inverse second point')
  copy=model;t=copy%transform(x)
  call require(associated(copy%kernel_function),'model assignment retains borrowed callback')
  call require(maxval(abs(t-z))<1.e-14_dp,'copied callable model projection')
  model%fit_inverse_transform=.false.;z=model%fit_transform(s);t=model%transform(x)
  call require(maxval(abs(z-t))<1.e-14_dp,'raw CSR callable fit and dense query')
  call require(.not.allocated(model%x_fit_).and.allocated(model%x_fit_csr_),'owned CSR callable fit')
  call require(all(s%data==before%data).and.all(s%indices==before%indices).and. &
    all(s%indptr==before%indptr),'callable CSR caller preservation')
  model%kernel='linear';z=model%fit_transform(x)
  call require(abs(model%eigenvalues_(1)-.5_dp)<1.e-14_dp,'named refit ignores stored callback')
  print *,'Callable KernelPCA, analytic inverse, mixed storage and refits: PASS'
contains
  function laplace(a,b)result(value)
    real(dp),intent(in)::a(:),b(:)
    real(dp)::value
    value=exp(-scale*sum(abs(a-b)))
  end function
end program
