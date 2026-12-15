program reference_neighbor_graph_metrics
 use sklearn_common,only:dp,require
 use sklearn_neighbors,only:neighbor_metric_parameters
 use sklearn_neighbor_graph,only:kneighbors_transformer,radius_neighbors_transformer
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
 implicit none
 type(kneighbors_transformer)::kn,empty_kn
 type(radius_neighbors_transformer)::rn,empty_rn
 type(neighbor_metric_parameters)::params
 type(csr_matrix)::sx,sq,g
 real(dp),allocatable::x(:,:),q(:,:)
 integer::kind,n,p,m,storage,query_storage,op,k,mutate,status,i
 real(dp)::radius,power
 character(16)::metric,mode,algorithm,method
 character(32)::variant
 logical::object
 do
  read(*,*,iostat=status)kind,n,p,m,storage,query_storage,op,k,radius,power,metric,mode,algorithm,variant,mutate
  if(status/=0)exit
  allocate(x(n,p),q(m,p))
  do i=1,n;read(*,*)x(i,:);end do
  do i=1,m;read(*,*)q(i,:);end do
  sx=csr_from_dense(x,store_zeros=metric=='precomputed');sq=csr_from_dense(q,store_zeros=metric=='precomputed')
  kn=empty_kn;rn=empty_rn
  object=index(variant,'object_')==1
  if(object)then
   params=parameter_values(trim(variant(8:)),p)
  else
   params=parameter_values(trim(variant),p)
  end if
  if(kind==0)then
   kn%metric=metric;kn%p=power;kn%mode=mode;kn%algorithm=algorithm;kn%leaf_size=2
   if(object)then
    allocate(kn%metric_object,source=params%kernel(metric,power))
   else
    kn%metric_params=params
   end if
   kn%n_neighbors=k
   if(storage==0)then
    call kn%fit(x)
   else
    call kn%fit(sx)
   end if
   if(mutate/=0)then
    kn%metric='invalid';kn%p=-1;kn%algorithm='invalid';kn%leaf_size=-1
    kn%metric_params=parameter_values('weighted',p)
    kn%n_neighbors=min(3,n-2)
   end if
   select case(op)
   case(0)
    if(query_storage==0)then
     g=kn%transform(q)
    else
     g=kn%transform(sq)
    end if
   case(1)
    if(storage==0)then
     g=kn%fit_transform(x)
    else
     g=kn%fit_transform(sx)
    end if
   case(2)
    g=kn%transform()
   case(3)
    if(storage==0)then
     g=kn%transform(x,self_query=.true.)
    else
     g=kn%transform(sx,self_query=.true.)
    end if
   end select
   method=kn%fit_method_
  else
   rn%metric=metric;rn%p=power;rn%mode=mode;rn%algorithm=algorithm;rn%leaf_size=2
   if(object)then
    allocate(rn%metric_object,source=params%kernel(metric,power))
   else
    rn%metric_params=params
   end if
   rn%radius=radius
   if(storage==0)then
    call rn%fit(x)
   else
    call rn%fit(sx)
   end if
   if(mutate/=0)then
    rn%metric='invalid';rn%p=-1;rn%algorithm='invalid';rn%leaf_size=-1
    rn%metric_params=parameter_values('weighted',p)
    rn%radius=radius/2
   end if
   select case(op)
   case(0)
    if(query_storage==0)then
     g=rn%transform(q)
    else
     g=rn%transform(sq)
    end if
   case(1)
    if(storage==0)then
     g=rn%fit_transform(x)
    else
     g=rn%fit_transform(sx)
    end if
   case(2)
    g=rn%transform()
   case(3)
    if(storage==0)then
     g=rn%transform(x,self_query=.true.)
    else
     g=rn%transform(sx,self_query=.true.)
    end if
   end select
   method=rn%fit_method_
  end if
  write(*,'(*(i0,1x))')g%n_rows,g%n_cols,g%nnz()
  write(*,'(*(i0,1x))')g%indptr
  write(*,'(*(i0,1x))')g%indices
  write(*,'(*(es26.17e3,1x))')g%data
  select case(method)
  case('brute');write(*,'(i0)')0
  case('kd_tree');write(*,'(i0)')1
  case('ball_tree');write(*,'(i0)')2
  end select
  deallocate(x,q)
 end do
contains
  function parameter_values(which,features)result(value)
    character(*),intent(in)::which
    integer,intent(in)::features
    type(neighbor_metric_parameters)::value
    real(dp)::variance(features),precision(features,features),weights(features)
    integer::j
    variance=[(1._dp+.25_dp*j,j=1,features)];weights=[(.25_dp+.5_dp*j,j=1,features)]
    precision=0
    do j=1,features;precision(j,j)=1/variance(j);end do
    if(features>1)then
      precision(1,2)=.05_dp;precision(2,1)=.05_dp
    end if
    select case(which)
    case('none')
    case('weights');value%w=weights
    case('weighted');value%p=3;value%w=weights
    case('weighted_half');value%p=.5_dp;value%w=weights
    case('p1');value%p=1
    case('p2');value%p=2
    case('p3');value%p=3
    case('p_half');value%p=.5_dp
    case('p_zero');value%p=0
    case('p_nan');value%p=ieee_value(0._dp,ieee_quiet_nan)
    case('variance');value%v=variance
    case('variance_wrong');value%v=[variance,1._dp]
    case('variance_zero');value%v=spread(0._dp,1,features)
    case('precision');value%vi=precision
    case('precision_wrong');allocate(value%vi(features+1,features+1));value%vi=1
    case('covariance');allocate(value%covariance(features,features));value%covariance=0
      do j=1,features;value%covariance(j,j)=variance(j);end do
    case('covariance_precision');value%vi=precision
      allocate(value%covariance(features,features));value%covariance=0
      do j=1,features;value%covariance(j,j)=variance(j);end do
    case default;call require(.false.,'unknown parameter fixture')
    end select
  end function
end program
