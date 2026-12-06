! Internal dense SVM model adapters; sklearn 1.6.1 / retained LIBSVM notices.
! Preserve established model arithmetic and integer-degree controls separately
! from public pairwise-function validation. Native storage adapters are MIT.
module sklearn_model_kernels
  use sklearn_common,only:dp,require,check_x
  use sklearn_pairwise_products,only:linear_kernel
  use sklearn_sparse,only:csr_matrix
  implicit none
  private
  public::rbf_kernel,polynomial_kernel,sigmoid_kernel
  public::svm_matrix_kernel,svm_sparse_matrix_kernel
  abstract interface
    function svm_matrix_kernel(x,y) result(gram)
      import dp
      real(dp),intent(in)::x(:,:),y(:,:)
      real(dp),allocatable::gram(:,:)
    end function
    function svm_sparse_matrix_kernel(x,y) result(gram)
      import dp,csr_matrix
      type(csr_matrix),intent(in)::x,y
      real(dp),allocatable::gram(:,:)
    end function
  end interface
contains
  function rbf_kernel(x,y,gamma) result(d)
    real(dp), intent(in) :: x(:,:),y(:,:)
    real(dp), intent(in), optional :: gamma
    real(dp) :: d(size(x,1),size(y,1)),g
    g=1._dp/size(x,2); if(present(gamma)) g=gamma
    call require(g>=0,'gamma must be nonnegative')
    call check_x(x);call check_x(y);call require(size(x,2)==size(y,2),'model kernel feature mismatch')
    block
      integer::i,j
      do j=1,size(y,1)
        do i=1,size(x,1)
          d(i,j)=sum((x(i,:)-y(j,:))**2)
        end do
      end do
    end block
    d=exp(-g*d)
  end function
  function polynomial_kernel(x,y,degree,gamma,coef0) result(d)
    real(dp), intent(in) :: x(:,:),y(:,:)
    integer, intent(in), optional :: degree
    real(dp), intent(in), optional :: gamma,coef0
    real(dp) :: d(size(x,1),size(y,1)),g,c
    integer :: power
    power=3; g=1._dp/size(x,2); c=1
    if(present(degree)) power=degree
    if(present(gamma)) g=gamma
    if(present(coef0)) c=coef0
    d=(g*linear_kernel(x,y)+c)**power
  end function
  function sigmoid_kernel(x,y,gamma,coef0) result(d)
    real(dp), intent(in) :: x(:,:),y(:,:)
    real(dp), intent(in), optional :: gamma,coef0
    real(dp) :: d(size(x,1),size(y,1)),g,c
    g=1._dp/size(x,2); c=1
    if(present(gamma)) g=gamma
    if(present(coef0)) c=coef0
    d=tanh(g*linear_kernel(x,y)+c)
  end function
end module
