! Shared sklearn 1.6.1 BaseMixture.sample contract (BSD), native arrays (MIT).
module sklearn_mixture_sampling
  use sklearn_common,only:dp,require
  use sklearn_mixture_svd,only:covariance_sample_factor
  use sklearn_legacy_rng,only:legacy_random_state
  use sklearn_random_binomial,only:legacy_binomial
  use sklearn_kernel_dispatch,only:kernel_blas_dot
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite
  use,intrinsic::ieee_exceptions
  implicit none
  private
  public::sample_gaussian_parameters
contains
  recursive real(dp)function numpy_sum(a)result(value)
    real(dp),intent(in)::a(:)
    real(dp)::lane(8)
    integer::n,i,whole,half
    n=size(a);value=-0._dp
    if(n<8)then
      do i=1,n
        value=value+a(i)
      end do
    else if(n<=128)then
      lane=a(:8);whole=n-mod(n,8)
      do i=9,whole,8
        lane=lane+a(i:i+7)
      end do
      value=((lane(1)+lane(2))+(lane(3)+lane(4)))+((lane(5)+lane(6))+(lane(7)+lane(8)))
      do i=whole+1,n
        value=value+a(i)
      end do
    else
      half=n/2;half=half-mod(half,8);value=numpy_sum(a(:half))+numpy_sum(a(half+1:))
    end if
  end function
  function product(a,b)result(c)
    real(dp),intent(in)::a(:,:),b(:,:)
    real(dp)::c(size(a,1),size(b,2))
    integer::i,j
    call require(size(a,2)==size(b,1),'Gaussian mixture internal product shape mismatch')
    do j=1,size(b,2)
      do i=1,size(a,1)
        c(i,j)=kernel_blas_dot(a(i,:),b(:,j),size(a,1),size(b,2),i,j)
      end do
    end do
  end function
  subroutine sample_gaussian_parameters(n,weights,means,covariances,covariance_type,rng,x,labels)
    integer,intent(in)::n
    real(dp),intent(in)::weights(:),means(:,:),covariances(:,:,:)
    character(*),intent(in)::covariance_type
    type(legacy_random_state),intent(inout)::rng
    real(dp),allocatable,intent(out)::x(:,:)
    integer,allocatable,intent(out)::labels(:)
    real(dp),allocatable::z(:,:),factor(:,:)
    real(dp)::remaining_p
    integer::p,k,c,i,j,row,remaining
    integer,allocatable::counts(:)
    type(ieee_status_type)::status
    call ieee_get_status(status)
    call ieee_set_halting_mode(ieee_all,.false.)
    call require(n>=1,'mixture sample count must be positive')
    p=size(means,2);k=size(weights)
    call require(all(ieee_is_finite(weights)),'mixture sampling weights must be finite')
    call require(all(weights>=0).and.all(weights<=1),'mixture sampling weights must lie in [0,1]')
    call require(numpy_sum(weights(:k-1))<=1+1.e-12_dp,'mixture sampling probabilities exceed one')
    allocate(counts(k));counts=0
    remaining=n;remaining_p=1
    do c=1,k-1
      counts(c)=legacy_binomial(remaining,weights(c)/remaining_p,rng);remaining=remaining-counts(c)
      if(remaining<=0)exit
      remaining_p=remaining_p-weights(c)
    end do
    if(remaining>0)counts(k)=remaining
    allocate(x(n,p),labels(n));row=0
    if(covariance_type=='full'.or.covariance_type=='tied')allocate(factor(p,p))
    do c=1,k
      allocate(z(counts(c),p))
      do i=1,counts(c)
        do j=1,p
          z(i,j)=rng%normal()
        end do
      end do
      if(covariance_type=='full'.or.covariance_type=='tied')then
        call covariance_sample_factor(covariances(:,:,c),factor)
        x(row+1:row+counts(c),:)=product(z,factor)+spread(means(c,:),1,counts(c))
      else
        x(row+1:row+counts(c),:)=z*spread(sqrt([(covariances(j,j,c),j=1,p)]),1,counts(c))+ &
          spread(means(c,:),1,counts(c))
      end if
      labels(row+1:row+counts(c))=c-1;row=row+counts(c);deallocate(z)
    end do
    call ieee_set_status(status)
  end subroutine
end module
