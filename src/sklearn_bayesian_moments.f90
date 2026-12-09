! sklearn 1.6.1 Gaussian sufficient statistics and Bayesian Wishart updates.
! BSD attribution retained in THIRD_PARTY_NOTICES.md; native integration MIT.
module sklearn_bayesian_moments
  use sklearn_common,only:dp,require
  use sklearn_mixture_logprob,only:mixture_numpy_sum
  use sklearn_kernel_dispatch,only:kernel_blas_dot
  implicit none
  private
  public::bayesian_tied_covariance,bayesian_gaussian_statistics,bayesian_wishart_covariances
contains
  function product(a,b)result(c)
    real(dp),intent(in)::a(:,:),b(:,:)
    real(dp)::c(size(a,1),size(b,2))
    integer::i,j
    call require(size(a,2)==size(b,1),'Bayesian moments internal product shape mismatch')
    do j=1,size(b,2)
      do i=1,size(a,1)
        c(i,j)=kernel_blas_dot(a(i,:),b(:,j),size(a,1),size(b,2),i,j)
      enddo
    enddo
  end function
  subroutine bayesian_gaussian_statistics(x,resp,reg,covariance_type,nk,means,covariances)
    real(dp),intent(in)::x(:,:),resp(:,:),reg
    character(*),intent(in)::covariance_type
    real(dp),intent(out)::nk(:),means(:,:),covariances(:,:,:)
    real(dp),allocatable::cross(:,:),pooled(:,:),delta(:,:),diagonal(:,:)
    real(dp)::average
    integer::n,p,k,i,j,c
    n=size(x,1);p=size(x,2);k=size(resp,2)
    call require(n>=1.and.p>=1.and.k>=1,'Bayesian Gaussian statistics require nonempty dimensions')
    call require(size(resp,1)==n.and.size(nk)==k.and.all(shape(means)==[k,p]).and. &
      all(shape(covariances)==[p,p,k]),'Bayesian Gaussian statistics shape mismatch')
    nk=0
    do i=1,n
      nk=nk+resp(i,:)
    enddo
    nk=nk+10*epsilon(1._dp)
    if(k==1)nk(1)=mixture_numpy_sum(resp(:,1))+10*epsilon(1._dp)
    cross=product(transpose(resp),x);means=cross/spread(nk,2,p)
    covariances=0
    select case(covariance_type)
    case('full')
      do c=1,k
        delta=x-spread(means(c,:),1,n)
        covariances(:,:,c)=product(transpose(delta)*spread(resp(:,c),1,p),delta)/nk(c)
      enddo
    case('tied')
      pooled=(product(transpose(x),x)-product(transpose(means)*spread(nk,1,p),means))/mixture_numpy_sum(nk)
      covariances=spread(pooled,3,k)
    case('diag','spherical')
      diagonal=(product(transpose(resp),x*x)/spread(nk,2,p)- &
        2*(means*cross/spread(nk,2,p)))+means**2
      diagonal=diagonal+reg
      do c=1,k
        if(covariance_type=='spherical')then
          average=mixture_numpy_sum(diagonal(c,:))/p;diagonal(c,:)=average
        endif
        do j=1,p
          covariances(j,j,c)=diagonal(c,j)
        enddo
      enddo
    case default
      call require(.false.,'unknown Bayesian Gaussian statistics covariance type')
    end select
    if(covariance_type=='full'.or.covariance_type=='tied')then
      do c=1,k
        do j=1,p
          covariances(j,j,c)=covariances(j,j,c)+reg
        enddo
      enddo
    endif
  end subroutine
  subroutine bayesian_wishart_covariances(prior,sk,nk,mean_precision,mean_precision_prior, &
      degrees_prior,xk,mean_prior,covariance_type,covariances,degrees)
    real(dp),intent(in)::prior(:,:),sk(:,:,:),nk(:),mean_precision(:),mean_precision_prior,degrees_prior
    real(dp),intent(in)::xk(:,:),mean_prior(:)
    character(*),intent(in)::covariance_type
    real(dp),intent(out)::covariances(:,:,:),degrees(:)
    real(dp)::diff(size(mean_prior)),factor,average
    real(dp),allocatable::outer(:,:)
    integer::k,p,c,j
    k=size(nk);p=size(mean_prior)
    call require(k>=1.and.p>=1,'Bayesian Wishart moments require components and features')
    call require(all(shape(xk)==[k,p]).and.size(mean_precision)==k.and.size(degrees)==k, &
      'Bayesian Wishart component shape mismatch')
    call require(all(shape(prior)==[p,p]).and.all(shape(sk)==[p,p,k]).and. &
      all(shape(covariances)==[p,p,k]),'Bayesian Wishart covariance shape mismatch')
    covariances=0
    if(covariance_type=='tied')then
      call bayesian_tied_covariance(prior,sk(:,:,1),nk,mean_precision,mean_precision_prior, &
        degrees_prior,xk,mean_prior,covariances(:,:,1),average)
      degrees=average
      do c=2,k
        covariances(:,:,c)=covariances(:,:,1)
      enddo
      return
    endif
    degrees=degrees_prior+nk
    do c=1,k
      diff=xk(c,:)-mean_prior
      select case(covariance_type)
      case('full')
        outer=spread(diff,2,p)*spread(diff,1,p)
        factor=(nk(c)*mean_precision_prior)/mean_precision(c)
        covariances(:,:,c)=(prior+nk(c)*sk(:,:,c))+factor*outer
      case('diag')
        factor=mean_precision_prior/mean_precision(c)
        do j=1,p
          covariances(j,j,c)=prior(j,j)+nk(c)*(sk(j,j,c)+factor*(diff(j)**2))
        enddo
      case('spherical')
        average=mixture_numpy_sum(diff**2)/p
        average=prior(1,1)+nk(c)*(sk(1,1,c)+(mean_precision_prior/mean_precision(c))*average)
        do j=1,p
          covariances(j,j,c)=average
        enddo
      case default
        call require(.false.,'unknown Bayesian Wishart covariance type')
      end select
      covariances(:,:,c)=covariances(:,:,c)/degrees(c)
    enddo
  end subroutine
  subroutine bayesian_tied_covariance(prior,sk,nk,mean_precision,mean_precision_prior, &
      degrees_prior,xk,mean_prior,covariance,degrees)
    real(dp),intent(in)::prior(:,:),sk(:,:),nk(:),mean_precision(:),mean_precision_prior,degrees_prior
    real(dp),intent(in)::xk(:,:),mean_prior(:)
    real(dp),intent(out)::covariance(:,:),degrees
    real(dp)::diff(size(xk,1),size(xk,2)),weighted(size(xk,2),size(xk,1))
    real(dp)::cross(size(xk,2),size(xk,2)),total
    integer::k,p,i,j
    k=size(nk);p=size(mean_prior)
    call require(k>=1.and.p>=1,'Bayesian tied moments require components and features')
    call require(all(shape(xk)==[k,p]).and.size(mean_precision)==k,'Bayesian tied component shape mismatch')
    call require(all(shape(prior)==[p,p]).and.all(shape(sk)==[p,p]).and. &
      all(shape(covariance)==[p,p]),'Bayesian tied covariance shape mismatch')
    total=mixture_numpy_sum(nk);degrees=degrees_prior+total/k
    diff=xk-spread(mean_prior,1,k)
    weighted=spread(nk/mean_precision,1,p)*transpose(diff)
    do j=1,p
      do i=1,p
        cross(i,j)=kernel_blas_dot(weighted(i,:),diff(:,j),p,p,i,j)
      enddo
    enddo
    covariance=(prior+sk*total/k)+(mean_precision_prior/k)*cross
    covariance=covariance/degrees
  end subroutine
end module
