! Public sklearn 1.6.1 utils/extmath.py randomized_range_finder (BSD-3-Clause).
! Native typed dense/CSR and scalar/state RNG adapters are MIT contributions.
module sklearn_randomized_range
  use sklearn_common,only:dp
  use sklearn_sparse,only:csr_matrix
  use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
  use sklearn_randomized_svd_core,only:randomized_range_core
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  private
  public::randomized_range_finder
  interface randomized_range_finder
    module procedure range_dense_seed,range_dense_seed64,range_dense_state
    module procedure range_sparse_seed,range_sparse_seed64,range_sparse_state
  end interface
contains
  function range_dense_seed(a,size,n_iter,power_iteration_normalizer,random_state) result(q)
    real(dp),intent(in)::a(:,:)
    integer,intent(in)::size,n_iter
    character(*),optional,intent(in)::power_iteration_normalizer
    integer,optional,intent(in)::random_state
    real(dp),allocatable::q(:,:)
    type(legacy_random_state)::rng
    integer::seed
    seed=0;if(present(random_state))seed=random_state
    call rng%seed(seed)
    q=randomized_range_core(a,size,n_iter,rng,power_iteration_normalizer)
  end function
  function range_dense_seed64(a,size,n_iter,power_iteration_normalizer,random_state) result(q)
    real(dp),intent(in)::a(:,:)
    integer,intent(in)::size,n_iter
    character(*),optional,intent(in)::power_iteration_normalizer
    integer(int64),intent(in)::random_state
    real(dp),allocatable::q(:,:)
    type(legacy_random_state)::rng
    call seed_legacy_uint32(rng,random_state)
    q=randomized_range_core(a,size,n_iter,rng,power_iteration_normalizer)
  end function
  function range_dense_state(a,size,n_iter,power_iteration_normalizer,random_state) result(q)
    real(dp),intent(in)::a(:,:)
    integer,intent(in)::size,n_iter
    character(*),optional,intent(in)::power_iteration_normalizer
    type(legacy_random_state),intent(inout)::random_state
    real(dp),allocatable::q(:,:)
    q=randomized_range_core(a,size,n_iter,random_state,power_iteration_normalizer)
  end function
  function range_sparse_seed(a,size,n_iter,power_iteration_normalizer,random_state) result(q)
    type(csr_matrix),intent(in)::a
    integer,intent(in)::size,n_iter
    character(*),optional,intent(in)::power_iteration_normalizer
    integer,optional,intent(in)::random_state
    real(dp),allocatable::q(:,:)
    type(legacy_random_state)::rng
    integer::seed
    seed=0;if(present(random_state))seed=random_state
    call rng%seed(seed)
    q=randomized_range_core(a,size,n_iter,rng,power_iteration_normalizer)
  end function
  function range_sparse_seed64(a,size,n_iter,power_iteration_normalizer,random_state) result(q)
    type(csr_matrix),intent(in)::a
    integer,intent(in)::size,n_iter
    character(*),optional,intent(in)::power_iteration_normalizer
    integer(int64),intent(in)::random_state
    real(dp),allocatable::q(:,:)
    type(legacy_random_state)::rng
    call seed_legacy_uint32(rng,random_state)
    q=randomized_range_core(a,size,n_iter,rng,power_iteration_normalizer)
  end function
  function range_sparse_state(a,size,n_iter,power_iteration_normalizer,random_state) result(q)
    type(csr_matrix),intent(in)::a
    integer,intent(in)::size,n_iter
    character(*),optional,intent(in)::power_iteration_normalizer
    type(legacy_random_state),intent(inout)::random_state
    real(dp),allocatable::q(:,:)
    q=randomized_range_core(a,size,n_iter,random_state,power_iteration_normalizer)
  end function
end module
