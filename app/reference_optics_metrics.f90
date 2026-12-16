program reference_optics_metrics
 use sklearn_common,only:dp,require
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_positive_inf
 use sklearn_optics,only:optics,optics_graph_result,compute_optics_graph
 use sklearn_neighbor_metric_params,only:neighbor_metric_parameters
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 implicit none
 type(optics)::model
 type(optics_graph_result)::graph
 type(csr_matrix)::sparse
 real(dp),allocatable::x(:,:)
 integer::n,p,storage,variant,i,j,ios
 do
  read(*,*,iostat=ios)n,p,storage,variant,model%metric,model%algorithm,model%max_eps,model%p,model%min_samples,model%leaf_size,model%cluster_method
  if(ios/=0)exit
  allocate(x(n,p));do i=1,n;read(*,*)x(i,:);end do
  model%metric_params=neighbor_metric_parameters();model%eps=-1
  select case(variant)
  case(1);model%metric_params%p=3._dp;model%metric_params%w=[(real(j,dp)/p,j=1,p)]
  case(2);model%metric_params%v=[(real(j,dp),j=1,p)]
  case(3)
   allocate(model%metric_params%vi(p,p));model%metric_params%vi=0
   do j=1,p;model%metric_params%vi(j,j)=1._dp/j;end do
  case(4);model%metric_params%p=1._dp
  case(14);model%metric_params%p=.5_dp
  case(15);model%metric_params%p=ieee_value(0._dp,ieee_positive_inf)
  case(8)
   allocate(model%metric_params%covariance(p,p));model%metric_params%covariance=0
   do j=1,p;model%metric_params%covariance(j,j)=real(j,dp);end do
  end select
  if(storage==1)then
   sparse=csr_from_dense(x);call model%fit(sparse)
   graph=compute_optics_graph(sparse,model%min_samples,model%max_eps,model%metric,model%p, &
     metric_params=model%metric_params,algorithm=model%algorithm,leaf_size=model%leaf_size)
  else
   call model%fit(x)
   if(variant==11)then
    graph=compute_optics_graph(x,model%min_samples,model%max_eps,distance=distance,algorithm=model%algorithm,leaf_size=model%leaf_size)
   else
    graph=compute_optics_graph(x,model%min_samples,model%max_eps,model%metric,model%p, &
      metric_params=model%metric_params,algorithm=model%algorithm,leaf_size=model%leaf_size)
   end if
  end if
  write(*,'(*(i0,1x))')model%ordering_
  write(*,'(*(es26.17e3,1x))')model%core_distances_
  write(*,'(*(es26.17e3,1x))')model%reachability_
  write(*,'(*(i0,1x))')model%predecessor_
  write(*,'(*(i0,1x))')model%labels_
  write(*,'(*(i0,1x))')transpose(model%cluster_hierarchy_)
  write(*,'(*(i0,1x))')graph%ordering
  write(*,'(*(es26.17e3,1x))')graph%core_distances
  write(*,'(*(es26.17e3,1x))')graph%reachability
  write(*,'(*(i0,1x))')graph%predecessor
  deallocate(x)
 end do
contains
 function distance(x,y)result(value)
  real(dp),intent(in)::x(:),y(:)
  real(dp)::value
  value=sqrt(sum((x-y)**2))
 end function
end program
