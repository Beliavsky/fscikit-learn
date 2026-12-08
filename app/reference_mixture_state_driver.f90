program reference_mixture_state_driver
  use sklearn_common,only:dp
  use,intrinsic::iso_fortran_env,only:int64
  use sklearn_mixture,only:gaussian_mixture
  use sklearn_legacy_rng,only:legacy_random_state
  implicit none
  type(gaussian_mixture)::model
  type(legacy_random_state)::rng,probe
  integer::n,p,k,seed,init,cov,limit,runs,warm,prime,explicit,draws,ios,i,j,stage
  real(dp),allocatable::x(:,:),q(:,:),samples(:,:)
  real(dp)::discard,normals(5)
  integer,allocatable::labels(:),fit_labels(:)
  integer(int64)::raw(630)
  character(20),parameter::inits(4)=[character(20)::'kmeans','random','random_from_data','k-means++']
  character(16),parameter::covs(4)=[character(16)::'full','tied','diag','spherical']
  do
    read(*,*,iostat=ios)n,p,k,seed,init,cov,limit,runs,warm,prime,explicit,draws
    if(ios/=0)exit
    allocate(x(n,p),q(3,p))
    do i=1,n
      read(*,*)x(i,:)
    end do
    do i=1,3
      read(*,*)q(i,:)
    end do
    model=gaussian_mixture(n_components=k,random_state=seed,init_params=inits(init), &
      covariance_type=covs(cov),max_iter=limit,n_init=runs,warm_start=warm==1,reg_covar=1.e-4_dp,tol=1.e-4_dp)
    if(explicit==1)then
      model%weights_init=spread(1._dp/k,1,k);model%means_init=x(:k,:)
      allocate(model%precisions_init(p,p,merge(1,k,cov==2)));model%precisions_init=0
      do j=1,p
        model%precisions_init(j,j,:)=1
      end do
    end if
    call rng%seed(seed)
    if(prime==1)discard=rng%normal()
    do stage=1,2
      if(stage==1)then
        call model%fit(x,rng);fit_labels=model%predict(x)
      else
        fit_labels=model%fit_predict(x,random_state_stream=rng)
      end if
      write(*,'(a)')'FIT'
      write(*,*)model%n_iter_,merge(1,0,model%converged_)
      write(*,'(*(es26.17e3,1x))')model%lower_bound_,model%weights_,model%means_,model%covariances_, &
        model%precisions_,model%precisions_cholesky_,model%score_samples(q),model%predict_proba(q)
      write(*,*)fit_labels
      call suffix()
      do j=1,2
        call model%sample(draws,samples,labels,random_state_stream=rng)
        write(*,'(a)')'SAMPLE'
        write(*,'(*(es26.17e3,1x))')samples
        write(*,*)labels
        call suffix()
      end do
    end do
    deallocate(x,q)
  end do
contains
  subroutine suffix()
    integer::t
    probe=rng
    do t=1,5
      normals(t)=probe%normal()
    end do
    do t=1,630
      raw(t)=probe%raw_uint32()
    end do
    write(*,'(*(es26.17e3,1x))')normals
    write(*,*)raw
  end subroutine
end program
