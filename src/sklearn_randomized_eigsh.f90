! sklearn 1.6.1 utils/extmath.py _randomized_eigsh (BSD-3-Clause).
! See THIRD_PARTY_NOTICES.md and LICENSES/scikit-learn-COPYING.
! Original native result and dense/CSR RNG adapters are MIT contributions.
module sklearn_randomized_eigsh
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix
  use sklearn_randomized_svd,only:randomized_svd,randomized_svd_result
  use sklearn_legacy_rng,only:legacy_random_state
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  private
  public::randomized_eigsh,randomized_eigsh_result
  type::randomized_eigsh_result
    real(dp),allocatable::eigenvalues(:),eigenvectors(:,:)
  end type
  interface randomized_eigsh
    module procedure eig_dense_seed,eig_dense_seed64,eig_dense_state
    module procedure eig_sparse_seed,eig_sparse_seed64,eig_sparse_state
  end interface
contains
  subroutine check_selection(selection)
    character(*),optional,intent(in)::selection
    if(.not.present(selection))return
    call require(selection/='value','randomized_eigsh selection=value is not implemented in sklearn 1.6.1')
    call require(len(selection)==6.and.selection=='module','invalid randomized_eigsh selection')
  end subroutine
  function signed_factors(factors)result(out)
    type(randomized_svd_result),intent(in)::factors
    type(randomized_eigsh_result)::out
    real(dp)::orientation
    integer::j
    out%eigenvectors=factors%u;out%eigenvalues=factors%s
    do j=1,size(out%eigenvalues)
      orientation=dot_product(factors%vt(j,:),factors%u(:,j))
      if(orientation<0)then
        out%eigenvalues(j)=-out%eigenvalues(j)
      else if(orientation==0)then
        out%eigenvalues(j)=0
      end if
    end do
  end function
  function eig_dense_seed(a,n_components,n_oversamples,n_iter,power_iteration_normalizer,selection,random_state)result(out)
    real(dp),intent(in)::a(:,:)
    integer,intent(in)::n_components
    integer,optional,intent(in)::n_oversamples,n_iter
    character(*),optional,intent(in)::power_iteration_normalizer,selection
    integer,optional,intent(in)::random_state
    type(randomized_eigsh_result)::out
    type(randomized_svd_result)::factors
    call check_selection(selection)
    call require(size(a,1)==size(a,2),'randomized_eigsh requires a square matrix')
    factors=randomized_svd(a,n_components,n_oversamples=n_oversamples,n_iter=n_iter, &
      power_iteration_normalizer=power_iteration_normalizer,flip_sign=.false.,random_state=random_state)
    out=signed_factors(factors)
  end function
  function eig_dense_seed64(a,n_components,n_oversamples,n_iter,power_iteration_normalizer,selection,random_state)result(out)
    real(dp),intent(in)::a(:,:)
    integer,intent(in)::n_components
    integer,optional,intent(in)::n_oversamples,n_iter
    character(*),optional,intent(in)::power_iteration_normalizer,selection
    integer(int64),intent(in)::random_state
    type(randomized_eigsh_result)::out
    type(randomized_svd_result)::factors
    call check_selection(selection)
    call require(size(a,1)==size(a,2),'randomized_eigsh requires a square matrix')
    factors=randomized_svd(a,n_components,n_oversamples=n_oversamples,n_iter=n_iter, &
      power_iteration_normalizer=power_iteration_normalizer,flip_sign=.false.,random_state=random_state)
    out=signed_factors(factors)
  end function
  function eig_dense_state(a,n_components,n_oversamples,n_iter,power_iteration_normalizer,selection,random_state)result(out)
    real(dp),intent(in)::a(:,:)
    integer,intent(in)::n_components
    integer,optional,intent(in)::n_oversamples,n_iter
    character(*),optional,intent(in)::power_iteration_normalizer,selection
    type(legacy_random_state),intent(inout)::random_state
    type(randomized_eigsh_result)::out
    type(randomized_svd_result)::factors
    call check_selection(selection)
    call require(size(a,1)==size(a,2),'randomized_eigsh requires a square matrix')
    factors=randomized_svd(a,n_components,n_oversamples=n_oversamples,n_iter=n_iter, &
      power_iteration_normalizer=power_iteration_normalizer,flip_sign=.false.,random_state=random_state)
    out=signed_factors(factors)
  end function
  function eig_sparse_seed(a,n_components,n_oversamples,n_iter,power_iteration_normalizer,selection,random_state)result(out)
    type(csr_matrix),intent(in)::a
    integer,intent(in)::n_components
    integer,optional,intent(in)::n_oversamples,n_iter
    character(*),optional,intent(in)::power_iteration_normalizer,selection
    integer,optional,intent(in)::random_state
    type(randomized_eigsh_result)::out
    type(randomized_svd_result)::factors
    call check_selection(selection)
    call require(a%n_rows==a%n_cols,'randomized_eigsh requires a square matrix')
    factors=randomized_svd(a,n_components,n_oversamples=n_oversamples,n_iter=n_iter, &
      power_iteration_normalizer=power_iteration_normalizer,flip_sign=.false.,random_state=random_state)
    out=signed_factors(factors)
  end function
  function eig_sparse_seed64(a,n_components,n_oversamples,n_iter,power_iteration_normalizer,selection,random_state)result(out)
    type(csr_matrix),intent(in)::a
    integer,intent(in)::n_components
    integer,optional,intent(in)::n_oversamples,n_iter
    character(*),optional,intent(in)::power_iteration_normalizer,selection
    integer(int64),intent(in)::random_state
    type(randomized_eigsh_result)::out
    type(randomized_svd_result)::factors
    call check_selection(selection)
    call require(a%n_rows==a%n_cols,'randomized_eigsh requires a square matrix')
    factors=randomized_svd(a,n_components,n_oversamples=n_oversamples,n_iter=n_iter, &
      power_iteration_normalizer=power_iteration_normalizer,flip_sign=.false.,random_state=random_state)
    out=signed_factors(factors)
  end function
  function eig_sparse_state(a,n_components,n_oversamples,n_iter,power_iteration_normalizer,selection,random_state)result(out)
    type(csr_matrix),intent(in)::a
    integer,intent(in)::n_components
    integer,optional,intent(in)::n_oversamples,n_iter
    character(*),optional,intent(in)::power_iteration_normalizer,selection
    type(legacy_random_state),intent(inout)::random_state
    type(randomized_eigsh_result)::out
    type(randomized_svd_result)::factors
    call check_selection(selection)
    call require(a%n_rows==a%n_cols,'randomized_eigsh requires a square matrix')
    factors=randomized_svd(a,n_components,n_oversamples=n_oversamples,n_iter=n_iter, &
      power_iteration_normalizer=power_iteration_normalizer,flip_sign=.false.,random_state=random_state)
    out=signed_factors(factors)
  end function
end module
