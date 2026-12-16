program reference_hdbscan_metrics
 use sklearn_common,only:dp,require
 use sklearn_hdbscan,only:hdbscan
 use sklearn_neighbor_metric_params,only:neighbor_metric_parameters
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 implicit none
 type(hdbscan)::model
 type(csr_matrix)::sparse
 real(dp),allocatable::x(:,:),original(:,:)
 integer::n,p,storage,variant,i,j,ios
 do
  read(*,*,iostat=ios)n,p,storage,variant,model%metric,model%min_cluster_size,model%min_samples,model%alpha,model%cluster_selection_method,model%store_centers
  if(ios/=0)exit
  allocate(x(n,p));do i=1,n;read(*,*)x(i,:);end do
  original=x;model%metric_params=neighbor_metric_parameters();nullify(model%metric_function)
  select case(variant)
  case(1);model%metric_params%p=3._dp;model%metric_params%w=[(real(j,dp)/(p+1),j=1,p)]
  case(2);model%metric_params%v=[(real(j,dp),j=1,p)]
  case(3)
   allocate(model%metric_params%vi(p,p));model%metric_params%vi=0
   do j=1,p;model%metric_params%vi(j,j)=1._dp/j;end do
  case(4);model%metric_params%p=.5_dp
  case(5,6);model%metric_function=>distance;model%metric='precomputed'
  end select
  if(storage==1)then;sparse=csr_from_dense(x);call model%fit(sparse)
  else;call model%fit(x);end if
  call require(all(x==original),'HDBSCAN changed dense features')
  write(*,'(*(i0,1x))')model%labels_
  write(*,'(*(es26.17e3,1x))')model%probabilities_
  write(*,'(*(i0,1x))')transpose(model%children_)
  write(*,'(*(es26.17e3,1x))')model%distances_
  write(*,'(*(i0,1x))')model%cluster_sizes_
  write(*,'(*(es26.17e3,1x))')model%core_distances_
  if(allocated(model%centroids_))then;write(*,'(*(es26.17e3,1x))')transpose(model%centroids_)
  else;write(*,*);end if
  if(allocated(model%medoids_))then;write(*,'(*(es26.17e3,1x))')transpose(model%medoids_)
  else;write(*,*);end if
  deallocate(x)
 end do
contains
 function distance(a,b)result(v)
  real(dp),intent(in)::a(:),b(:)
  real(dp)::v,d
  integer::j
  v=0
  do j=1,size(a);d=a(j)-b(j);v=v+d*d;end do
  v=sqrt(v)
  if(variant==6)v=1+v
 end function
end program
