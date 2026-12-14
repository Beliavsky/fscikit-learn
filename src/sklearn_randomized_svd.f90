! Public sklearn 1.6.1 utils/extmath.py randomized_svd (BSD-3-Clause).
! Typed result/RNG adapters are MIT; LAPACK backend retains BSD notices.
module sklearn_randomized_svd
  use sklearn_common,only:dp
  use sklearn_sparse,only:csr_matrix
  use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
  use sklearn_randomized_svd_core,only:core_svd=>randomized_svd
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  private
  public::randomized_svd,randomized_svd_result
  type::randomized_svd_result
    real(dp),allocatable::u(:,:),s(:),vt(:,:)
  end type
  interface randomized_svd
    module procedure svd_dense_seed,svd_dense_seed64,svd_dense_state
    module procedure svd_sparse_seed,svd_sparse_seed64,svd_sparse_state
  end interface
contains
  function svd_dense_seed(a,n_components,n_oversamples,n_iter,power_iteration_normalizer, &
      transpose,flip_sign,random_state,svd_lapack_driver) result(out)
    real(dp),intent(in)::a(:,:)
    integer,intent(in)::n_components
    integer,optional,intent(in)::n_oversamples,n_iter
    character(*),optional,intent(in)::power_iteration_normalizer,svd_lapack_driver
    logical,optional,intent(in)::transpose,flip_sign
    integer,optional,intent(in)::random_state
    type(randomized_svd_result)::out
    type(legacy_random_state)::rng
    integer::seed
    seed=0;if(present(random_state))seed=random_state
    call rng%seed(seed)
    call core_svd(a,n_components,rng,out%s,out%u,out%vt,n_iter,n_oversamples, &
      power_iteration_normalizer,flip_sign,transpose_input=transpose,source_contract=.true.,svd_lapack_driver=svd_lapack_driver)
  end function
  function svd_dense_seed64(a,n_components,n_oversamples,n_iter,power_iteration_normalizer, &
      transpose,flip_sign,random_state,svd_lapack_driver) result(out)
    real(dp),intent(in)::a(:,:)
    integer,intent(in)::n_components
    integer,optional,intent(in)::n_oversamples,n_iter
    character(*),optional,intent(in)::power_iteration_normalizer,svd_lapack_driver
    logical,optional,intent(in)::transpose,flip_sign
    integer(int64),intent(in)::random_state
    type(randomized_svd_result)::out
    type(legacy_random_state)::rng
    call seed_legacy_uint32(rng,random_state)
    call core_svd(a,n_components,rng,out%s,out%u,out%vt,n_iter,n_oversamples, &
      power_iteration_normalizer,flip_sign,transpose_input=transpose,source_contract=.true.,svd_lapack_driver=svd_lapack_driver)
  end function
  function svd_dense_state(a,n_components,n_oversamples,n_iter,power_iteration_normalizer, &
      transpose,flip_sign,random_state,svd_lapack_driver) result(out)
    real(dp),intent(in)::a(:,:)
    integer,intent(in)::n_components
    integer,optional,intent(in)::n_oversamples,n_iter
    character(*),optional,intent(in)::power_iteration_normalizer,svd_lapack_driver
    logical,optional,intent(in)::transpose,flip_sign
    type(legacy_random_state),intent(inout)::random_state
    type(randomized_svd_result)::out
    call core_svd(a,n_components,random_state,out%s,out%u,out%vt,n_iter,n_oversamples, &
      power_iteration_normalizer,flip_sign,transpose_input=transpose,source_contract=.true.,svd_lapack_driver=svd_lapack_driver)
  end function
  function svd_sparse_seed(a,n_components,n_oversamples,n_iter,power_iteration_normalizer, &
      transpose,flip_sign,random_state,svd_lapack_driver) result(out)
    type(csr_matrix),intent(in)::a
    integer,intent(in)::n_components
    integer,optional,intent(in)::n_oversamples,n_iter
    character(*),optional,intent(in)::power_iteration_normalizer,svd_lapack_driver
    logical,optional,intent(in)::transpose,flip_sign
    integer,optional,intent(in)::random_state
    type(randomized_svd_result)::out
    type(legacy_random_state)::rng
    integer::seed
    seed=0;if(present(random_state))seed=random_state
    call rng%seed(seed)
    call core_svd(a,n_components,rng,out%s,out%u,out%vt,n_iter,n_oversamples, &
      power_iteration_normalizer,flip_sign,transpose_input=transpose,source_contract=.true.,svd_lapack_driver=svd_lapack_driver)
  end function
  function svd_sparse_seed64(a,n_components,n_oversamples,n_iter,power_iteration_normalizer, &
      transpose,flip_sign,random_state,svd_lapack_driver) result(out)
    type(csr_matrix),intent(in)::a
    integer,intent(in)::n_components
    integer,optional,intent(in)::n_oversamples,n_iter
    character(*),optional,intent(in)::power_iteration_normalizer,svd_lapack_driver
    logical,optional,intent(in)::transpose,flip_sign
    integer(int64),intent(in)::random_state
    type(randomized_svd_result)::out
    type(legacy_random_state)::rng
    call seed_legacy_uint32(rng,random_state)
    call core_svd(a,n_components,rng,out%s,out%u,out%vt,n_iter,n_oversamples, &
      power_iteration_normalizer,flip_sign,transpose_input=transpose,source_contract=.true.,svd_lapack_driver=svd_lapack_driver)
  end function
  function svd_sparse_state(a,n_components,n_oversamples,n_iter,power_iteration_normalizer, &
      transpose,flip_sign,random_state,svd_lapack_driver) result(out)
    type(csr_matrix),intent(in)::a
    integer,intent(in)::n_components
    integer,optional,intent(in)::n_oversamples,n_iter
    character(*),optional,intent(in)::power_iteration_normalizer,svd_lapack_driver
    logical,optional,intent(in)::transpose,flip_sign
    type(legacy_random_state),intent(inout)::random_state
    type(randomized_svd_result)::out
    call core_svd(a,n_components,random_state,out%s,out%u,out%vt,n_iter,n_oversamples, &
      power_iteration_normalizer,flip_sign,transpose_input=transpose,source_contract=.true.,svd_lapack_driver=svd_lapack_driver)
  end function
end module
