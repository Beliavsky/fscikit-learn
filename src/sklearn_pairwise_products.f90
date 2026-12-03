! sklearn 1.6.1 metrics/pairwise.py linear/cosine wrappers (BSD-3-Clause).
! Typed return adapters and immutable ownership are native MIT contributions.
module sklearn_pairwise_products
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix
  use sklearn_kernel_dispatch,only:pairwise_kernels,kernel_sparse_product
  implicit none
  private
  public::linear_kernel,cosine_similarity,linear_kernel_csr,cosine_similarity_csr
  interface linear_kernel
    module procedure linear_kernel_dd,linear_kernel_ss,linear_kernel_sd,linear_kernel_ds
  end interface
  interface cosine_similarity
    module procedure cosine_similarity_dd,cosine_similarity_ss,cosine_similarity_sd,cosine_similarity_ds
  end interface
contains
  function linear_kernel_dd(x,y,dense_output)result(values)
    real(dp),target,intent(in)::x(:,:)
    real(dp),target,optional,intent(in)::y(:,:)
    logical,optional,intent(in)::dense_output
    real(dp),allocatable::values(:,:)
    values=pairwise_kernels(x,y,metric='linear')
  end function
  function linear_kernel_ss(x,y,dense_output)result(values)
    type(csr_matrix),target,intent(in)::x
    type(csr_matrix),target,optional,intent(in)::y
    logical,optional,intent(in)::dense_output
    real(dp),allocatable::values(:,:)
    if(present(dense_output))call require(dense_output,'use linear_kernel_csr for sparse output in the native API')
    values=pairwise_kernels(x,y,metric='linear')
  end function
  function linear_kernel_sd(x,y,dense_output)result(values)
    type(csr_matrix),target,intent(in)::x
    real(dp),target,intent(in)::y(:,:)
    logical,optional,intent(in)::dense_output
    real(dp),allocatable::values(:,:)
    values=pairwise_kernels(x,y,metric='linear')
  end function
  function linear_kernel_ds(x,y,dense_output)result(values)
    real(dp),target,intent(in)::x(:,:)
    type(csr_matrix),target,intent(in)::y
    logical,optional,intent(in)::dense_output
    real(dp),allocatable::values(:,:)
    values=pairwise_kernels(x,y,metric='linear')
  end function
  function linear_kernel_csr(x,y)result(values)
    type(csr_matrix),target,intent(in)::x
    type(csr_matrix),target,optional,intent(in)::y
    type(csr_matrix)::values
    if(present(y))then
      values=kernel_sparse_product(x,y,.false.)
    else
      values=kernel_sparse_product(x,x,.false.)
    end if
  end function
  function cosine_similarity_dd(x,y,dense_output)result(values)
    real(dp),target,intent(in)::x(:,:)
    real(dp),target,optional,intent(in)::y(:,:)
    logical,optional,intent(in)::dense_output
    real(dp),allocatable::values(:,:)
    values=pairwise_kernels(x,y,metric='cosine')
  end function
  function cosine_similarity_ss(x,y,dense_output)result(values)
    type(csr_matrix),target,intent(in)::x
    type(csr_matrix),target,optional,intent(in)::y
    logical,optional,intent(in)::dense_output
    real(dp),allocatable::values(:,:)
    if(present(dense_output))call require(dense_output,'use cosine_similarity_csr for sparse output in the native API')
    values=pairwise_kernels(x,y,metric='cosine')
  end function
  function cosine_similarity_sd(x,y,dense_output)result(values)
    type(csr_matrix),target,intent(in)::x
    real(dp),target,intent(in)::y(:,:)
    logical,optional,intent(in)::dense_output
    real(dp),allocatable::values(:,:)
    values=pairwise_kernels(x,y,metric='cosine')
  end function
  function cosine_similarity_ds(x,y,dense_output)result(values)
    real(dp),target,intent(in)::x(:,:)
    type(csr_matrix),target,intent(in)::y
    logical,optional,intent(in)::dense_output
    real(dp),allocatable::values(:,:)
    values=pairwise_kernels(x,y,metric='cosine')
  end function
  function cosine_similarity_csr(x,y)result(values)
    type(csr_matrix),target,intent(in)::x
    type(csr_matrix),target,optional,intent(in)::y
    type(csr_matrix)::values
    if(present(y))then
      values=kernel_sparse_product(x,y,.true.)
    else
      values=kernel_sparse_product(x,x,.true.)
    end if
  end function
end module
