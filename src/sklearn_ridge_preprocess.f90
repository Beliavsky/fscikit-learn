! sklearn 1.6.1 _preprocess_data / NumPy 2.2.6 average reduction order.
! Original MIT real64 adapters; upstream BSD notices in THIRD_PARTY_NOTICES.md.
module sklearn_ridge_preprocess
  use sklearn_common,only:dp
  use sklearn_ridge_sparse_moments,only:ridge_numpy_sum
  implicit none
  private
  public::ridge_target_mean,ridge_dense_means
contains
  real(dp) function ridge_target_mean(y,weights)result(mean)
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::weights(:)
    if(present(weights))then
      mean=ridge_numpy_sum(y*weights)/ridge_numpy_sum(weights)
    else
      mean=ridge_numpy_sum(y)/real(size(y),dp)
    end if
  end function

  function ridge_dense_means(x,weights)result(mean)
    real(dp),intent(in)::x(:,:)
    real(dp),optional,intent(in)::weights(:)
    real(dp),allocatable::mean(:)
    real(dp)::mass
    integer::i,j,n,p
    n=size(x,1);p=size(x,2);allocate(mean(p));mean=0
    ! Match NumPy's axis-zero reduction of ordinary C-contiguous input.
    ! A single column is contiguous and takes the pairwise reduction path.
    if(p==1)then
      mean(1)=ridge_target_mean(x(:,1),weights);return
    end if
    if(present(weights))then
      mass=ridge_numpy_sum(weights)
      do i=1,n
        do j=1,p;mean(j)=mean(j)+x(i,j)*weights(i);end do
      end do
    else
      mass=real(n,dp)
      do i=1,n
        do j=1,p;mean(j)=mean(j)+x(i,j);end do
      end do
    end if
    mean=mean/mass
  end function
end module
