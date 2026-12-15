program reference_density_metrics
 use sklearn_common,only:dp
 use sklearn_density,only:kernel_density
 use sklearn_neighbor_metric_params,only:neighbor_metric_parameters
 implicit none
 type(kernel_density)::model,empty
 real(dp),allocatable::x(:,:),q(:,:),weights(:),scores(:),training(:),after(:),draws(:,:),bounds(:,:,:),radii(:),masses(:)
 integer,allocatable::ids(:),spans(:,:)
 integer::n,p,m,leaf,weighted,breadth,status,i,j,b,method
 real(dp)::width,atol,rtol,total(2)
 character(16)::metric,variant,kernel,algorithm
 do
  read(*,*,iostat=status)n,p,m,leaf,weighted,breadth,width,atol,rtol,metric,variant,kernel,algorithm
  if(status/=0)exit
  allocate(x(n,p),q(m,p),weights(n));do i=1,n;read(*,*)x(i,:);end do
  do i=1,m;read(*,*)q(i,:);end do
  read(*,*)weights
  model=empty;model%metric=metric;model%algorithm=algorithm;model%kernel=kernel
  model%bandwidth=width;model%leaf_size=leaf;model%breadth_first=breadth==1;model%atol=atol;model%rtol=rtol
  select case(trim(variant))
  case('p3');model%metric_params%p=3
  case('weighted');model%metric_params%p=3;model%metric_params%w=[(1._dp+.25_dp*j,j=1,p)]
  case('p_half');model%metric_params%p=.5_dp
  case('p_nan');read_nan:block
   use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
   model%metric_params%p=ieee_value(0._dp,ieee_quiet_nan)
  end block read_nan
  case('p_negative_inf');read_inf:block
   use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_negative_inf
   model%metric_params%p=ieee_value(0._dp,ieee_negative_inf)
  end block read_inf
  case('variance','variance_zero');model%metric_params%v=[(1._dp+.25_dp*j,j=1,p)]
   if(variant=='variance_zero')model%metric_params%v(1)=0
  case('precision','covariance')
   if(variant=='precision')then
    allocate(model%metric_params%vi(p,p));model%metric_params%vi=0
    do j=1,p;model%metric_params%vi(j,j)=1/(1._dp+.25_dp*j);end do
    if(p>1)then;model%metric_params%vi(1,2)=.02_dp;model%metric_params%vi(2,1)=.02_dp;end if
   else
    allocate(model%metric_params%covariance(p,p));model%metric_params%covariance=0
    do j=1,p;model%metric_params%covariance(j,j)=1._dp+.25_dp*j;end do
   end if
  case('callback');model%metric_params%func=>custom_distance
  end select
  if(weighted==0)then;call model%fit(x);else;call model%fit(x,weights);end if
  training=model%score_samples(x);scores=model%score_samples(q);total=[model%score(x),model%score(q)]
  call model%get_tree_arrays(ids,spans,bounds,radii,masses)
  if(kernel=='gaussian'.or.kernel=='tophat')then;draws=model%sample(5,42)
  else;allocate(draws(0,p));end if
  model%metric='invalid';model%bandwidth=-1;model%metric_params=neighbor_metric_parameters();model%metric_params%p=-1
  after=model%score_samples(q);method=1;if(model%algorithm_=='ball_tree')method=2
  write(*,'(*(i0,1x))')method,n,p,model%n_nodes_,m
  write(*,'(*(es26.17e3,1x))')model%bandwidth_,model%weight_sum_
  write(*,'(*(es26.17e3,1x))')training
  write(*,'(*(es26.17e3,1x))')scores
  write(*,'(*(es26.17e3,1x))')total
  write(*,'(*(i0,1x))')ids
  write(*,'(*(i0,1x))')transpose(spans)
  write(*,'(*(es26.17e3,1x))')((bounds(b,i,:),i=1,size(radii)),b=1,2)
  write(*,'(*(es26.17e3,1x))')radii
  write(*,'(*(es26.17e3,1x))')masses
  write(*,'(*(es26.17e3,1x))')transpose(draws)
  write(*,'(*(es26.17e3,1x))')after
  deallocate(x,q,weights,scores,training,after,draws,bounds,radii,masses,ids,spans)
 end do
contains
 function custom_distance(x,y)result(value)
  real(dp),intent(in)::x(:),y(:)
  real(dp)::value
  value=sqrt(sum((x-y)**2))+.125_dp*sum(abs(x-y))
 end function
end program
