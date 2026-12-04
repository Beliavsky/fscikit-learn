! Internal retained estimator distance arithmetic; original MIT implementation.
! Public sklearn distance dispatch lives in sklearn_pairwise_distances.
module sklearn_model_distances
  use sklearn_common
  implicit none
  private
  public::pairwise_distances
contains
  function pairwise_distances(x,y,metric,p) result(d)
    real(dp), intent(in) :: x(:,:),y(:,:)
    character(*), intent(in), optional :: metric
    real(dp), intent(in), optional :: p
    real(dp) :: d(size(x,1),size(y,1)),power,nx,ny
    integer :: i,j
    character(16) :: kind
    call check_x(x); call check_x(y); call require(size(x,2)==size(y,2),'pairwise feature mismatch')
    kind='euclidean'; if(present(metric)) kind=metric
    power=2; if(present(p)) power=p
    call require(power>=1,'Minkowski p must be >=1')
    do j=1,size(y,1)
      do i=1,size(x,1)
        select case(trim(kind))
        case('euclidean'); d(i,j)=sqrt(sum((x(i,:)-y(j,:))**2))
        case('sqeuclidean'); d(i,j)=sum((x(i,:)-y(j,:))**2)
        case('manhattan','cityblock'); d(i,j)=sum(abs(x(i,:)-y(j,:)))
        case('chebyshev'); d(i,j)=maxval(abs(x(i,:)-y(j,:)))
        case('minkowski'); d(i,j)=sum(abs(x(i,:)-y(j,:))**power)**(1/power)
        case('cosine')
          nx=sqrt(sum(x(i,:)**2)); ny=sqrt(sum(y(j,:)**2)); d(i,j)=1
          if(nx>0.and.ny>0) d(i,j)=max(0._dp,min(2._dp,1-dot_product(x(i,:),y(j,:))/(nx*ny)))
        case default; call require(.false.,'unknown distance metric')
        end select
      end do
    end do
  end function
end module
