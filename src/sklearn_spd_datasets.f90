! sklearn 1.6.1 datasets/_samples_generator.py make_spd_matrix (BSD).
! Native SVD/RNG adapters are MIT; see THIRD_PARTY_NOTICES.md.
module sklearn_spd_datasets
  use sklearn_common, only: dp,require
  use sklearn_legacy_rng, only: legacy_random_state
  use sklearn_nystroem_svd, only: kernel_svd
  implicit none
  private
  public :: make_spd_matrix
  interface make_spd_matrix
    module procedure spd_seed,spd_state
  end interface
contains
  function spd_seed(n_dim,random_state) result(x)
    integer, intent(in) :: n_dim
    integer, optional, intent(in) :: random_state
    real(dp), allocatable :: x(:,:)
    type(legacy_random_state) :: rng
    integer :: seed
    seed=0;if(present(random_state)) seed=random_state
    call require(n_dim>=1,'make_spd_matrix n_dim must be positive')
    call rng%seed(seed);x=spd_state(n_dim,rng)
  end function
  function spd_state(n_dim,rng) result(x)
    integer, intent(in) :: n_dim
    type(legacy_random_state), intent(inout) :: rng
    real(dp), allocatable :: x(:,:),a(:,:),gram(:,:),u(:,:),v(:,:),s(:),core(:,:)
    integer :: i,j,status
    call require(n_dim>=1,'make_spd_matrix n_dim must be positive')
    allocate(a(n_dim,n_dim),gram(n_dim,n_dim),u(n_dim,n_dim),v(n_dim,n_dim),s(n_dim),core(n_dim,n_dim))
    ! NumPy draws the square array in C order, then draws the diagonal.
    do i=1,n_dim
      do j=1,n_dim
        a(i,j)=rng%uniform()
      end do
    end do
    gram=matmul(transpose(a),a)
    call kernel_svd(gram,u,s,v,status,100)
    call require(status==0,'make_spd_matrix SVD did not converge')
    core=1._dp
    do i=1,n_dim
      core(i,i)=core(i,i)+rng%uniform()
    end do
    ! For the PSD Gram matrix, V is a complete orthonormal eigenbasis.
    ! Using it on both sides preserves symmetry even near rank deficiency.
    ! Its signs can differ from SciPy DGESDD, changing seeded coordinates.
    x=matmul(matmul(v,core),transpose(v))
  end function
end module
