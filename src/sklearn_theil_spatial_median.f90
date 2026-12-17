! Modified Weiszfeld: sklearn 1.6.1 linear_model/_theil_sen.py (BSD-3-Clause).
! Original MIT typed implementation; NumPy/SciPy reduction adapters retain notices.
module sklearn_theil_spatial_median
 use sklearn_common,only:dp,argsort
 use sklearn_boosting_loss,only:numpy_sum=>boosting_sum
 use sklearn_theil_least_squares,only:theil_vector_norm
 implicit none
 private
 public::theil_spatial_median
contains
  subroutine theil_spatial_median(weights,max_iter,tol,center,n_iter,converged)
    real(dp), intent(in) :: weights(:,:),tol
    integer, intent(in) :: max_iter
    real(dp), intent(out) :: center(:)
    integer, intent(out) :: n_iter
    logical, intent(out) :: converged
    real(dp) :: old(size(center)),direction(size(center)),quotient(size(center)),diff(size(center))
    real(dp) :: norm,quotient_norm,denominator,mix
    real(dp)::inverse_norm(size(weights,1))
    integer :: i,it,used
    logical :: coincident
    if(size(center)==1) then
      center(1)=sample_median(weights(:,1)); n_iter=1; converged=.true.; return
    end if
    old=sum(weights,dim=1)/size(weights,1); converged=.false.
    do it=1,max_iter
      quotient=0; direction=0; denominator=0; coincident=.false.;used=0
      do i=1,size(weights,1)
        diff=weights(i,:)-old; norm=sqrt(numpy_sum(diff**2))
        if(norm>=epsilon(1._dp)) then
          quotient=quotient+diff/norm
          direction=direction+weights(i,:)/norm
          used=used+1;inverse_norm(used)=1/norm
        else
          coincident=.true.
        end if
      end do
      denominator=numpy_sum(inverse_norm(:used))
      quotient_norm=theil_vector_norm(quotient)
      if(quotient_norm>epsilon(1._dp)) then
        direction=direction/denominator
      else
        ! Preserve sklearn 1.6.1's modified-Weiszfeld zero-quotient convention.
        direction=1; quotient_norm=1
      end if
      mix=0
      if(coincident) mix=min(1._dp,1/quotient_norm)
      center=(1-mix)*direction+mix*old
      n_iter=it-1 ! sklearn reports the zero-based last Weiszfeld iteration.
      if(numpy_sum((center-old)**2)<tol**2) then
        converged=.true.; exit
      end if
      old=center
    end do
  end subroutine

  real(dp)function sample_median(values)result(median)
    real(dp),intent(in)::values(:)
    integer::order(size(values)),n
    n=size(values);order=argsort(values)
    median=.5_dp*(values(order((n+1)/2))+values(order(n/2+1)))
  end function
end module
