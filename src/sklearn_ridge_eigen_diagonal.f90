! sklearn 1.6.1 _RidgeGCV._decomp_diag / NumPy 2.2.6 reduction layout.
! Original MIT adapter; retained sklearn/NumPy BSD notices apply.
module sklearn_ridge_eigen_diagonal
  use sklearn_common,only:dp,require
  use sklearn_ridge_sparse_moments,only:ridge_numpy_sum
  implicit none
  private
  public::ridge_eigen_diagonal
contains
  function ridge_eigen_diagonal(q,weights)result(diagonal)
    real(dp),contiguous,intent(in)::q(:,:)
    real(dp),intent(in)::weights(:)
    real(dp),allocatable::diagonal(:)
    ! A separate rounded product is observable in NumPy's product then sum.
    ! VOLATILE prevents contraction with the subsequent addition under -O3.
    real(dp),volatile::term
    integer::i,k
    call require(size(weights)==size(q,2),'Ridge eigen diagonal weight length mismatch')
    allocate(diagonal(size(q,1)));diagonal=0
    if(size(weights)==0)return
    if(size(q,1)==1)then
      diagonal(1)=0._dp+ridge_numpy_sum(weights*q(1,:)**2)
      return
    end if
    ! F-contiguous factors have a strided last axis: accumulate each row in
    ! column order, without a matrix-vector FMA or a contiguous pairwise sum.
    do k=1,size(weights)
      do i=1,size(q,1)
        term=weights(k)*(q(i,k)*q(i,k))
        diagonal(i)=diagonal(i)+term
      end do
    end do
  end function
end module
