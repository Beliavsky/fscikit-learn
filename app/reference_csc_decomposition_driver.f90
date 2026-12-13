program reference_csc_decomposition_driver
  use sklearn_common,only:dp
  use sklearn_csc,only:csc_matrix,csc_from_dense
  use sklearn_decomposition,only:pca,truncated_svd
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
  implicit none
  type(csc_matrix)::x,canonical
  type(pca)::pc,second
  type(truncated_svd)::sv,other
  real(dp),allocatable::data(:,:),q(:,:),z(:,:),t(:,:),inv(:,:),separate(:,:)
  integer::n,p,nq,kind,solver,k,seed,white,storage,dim,i,j,a,b,m
  read(*,*)n,p,nq,kind,solver,k,seed,white,storage,dim
  allocate(data(n,p),q(nq,p));read(*,*)data;read(*,*)q
  x=csc_from_dense(data,store_zeros=storage==1)
  if(storage>=2)then
    canonical=x;m=x%nnz();deallocate(x%data,x%indices)
    allocate(x%data(3*m+1),x%indices(3*m+1));a=1
    do j=1,p
      x%indptr(j)=a
      do b=canonical%indptr(j+1)-1,canonical%indptr(j),-1
        x%indices(a:a+2)=canonical%indices(b)
        x%data(a:a+2)=[canonical%data(b)*.5_dp,0._dp,canonical%data(b)*.5_dp];a=a+3
      end do
    end do
    x%indptr(p+1)=a;x%indices(a)=1;x%data(a)=0
    if(storage==3)x%data(a)=ieee_value(0._dp,ieee_quiet_nan)
  end if
  if(kind==0)then
    pc%n_components=k;pc%random_state=seed;pc%whiten=white==1
    select case(solver)
    case(0);pc%svd_solver='auto'
    case(1);pc%svd_solver='arpack'
    case(2);pc%svd_solver='covariance_eigh'
    end select
    select case(dim)
    case(1);pc%dimension_mode='variance';pc%variance_fraction=.8_dp
    case(2);pc%dimension_mode='mle'
    case(3);pc%dimension_mode='zero'
    end select
    second=pc;z=pc%fit_transform(x);t=pc%transform(csc_from_dense(q))
    inv=pc%inverse_transform(csc_from_dense(t));call second%fit(x)
    separate=second%transform(csc_from_dense(q))
    write(*,'(*(es25.16e3,1x))')real(pc%n_components_,dp),pc%noise_variance_, &
      pc%mean_,pc%components_,pc%singular_values_,pc%explained_variance_,pc%explained_variance_ratio_, &
      z,t,inv,separate
  else
    sv%n_components=k;sv%random_state=seed;sv%n_iter=7
    sv%algorithm='arpack';if(solver==1)sv%algorithm='randomized'
    other=sv;z=sv%fit_transform(x);t=sv%transform(csc_from_dense(q));inv=sv%inverse_transform(t)
    call other%fit(x);separate=other%transform(csc_from_dense(q))
    write(*,'(*(es25.16e3,1x))')sv%components_,sv%singular_values_, &
      sv%explained_variance_,sv%explained_variance_ratio_,z,t,inv,separate
  end if
end program
