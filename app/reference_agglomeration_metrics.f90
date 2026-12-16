program reference_agglomeration_metrics
 use sklearn_common,only:dp
 use sklearn_cluster,only:agglomerative_clustering,feature_agglomeration
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_sparse,only:csr_from_dense
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
 implicit none
 type(agglomerative_clustering)::model,empty
 type(feature_agglomeration)::features,empty_features
 real(dp),allocatable::x(:,:),g(:,:),z(:,:),back(:,:)
 integer::n,p,feature,conn,variant,clusters,ios,i,j,objects,matrix_calls,point_calls
 real(dp)::threshold
 character(16)::linkage,full
 do
  read(*,*,iostat=ios)n,p,feature,conn,variant,linkage,full,clusters,threshold
  if(ios/=0)exit
  allocate(x(n,p));do i=1,n;read(*,*)x(i,:);end do
  objects=n;if(feature==1)objects=p
  allocate(g(objects,objects));g=0
  do i=1,objects-1
   if(conn==3.and.i==objects/2)cycle
   if(conn/=5)g(i,i+1)=1
  end do
  model=empty;features=empty_features;matrix_calls=0;point_calls=0
  model%metric='precomputed';model%metric_function=>point;model%metric_matrix_function=>matrix
  model%n_clusters=clusters;model%linkage=linkage;model%compute_full_tree=full;model%compute_distances=.true.
  if(threshold>=0)model%distance_threshold=threshold
  select case(conn)
  case(1);model%connectivity=g
  case(2);model%connectivity_mask=g/=0
  case(3,5);model%connectivity_csr=csr_from_dense(g)
  case(4);model%connectivity_function=>connect
  end select
  if(feature==1)then
   features%metric=model%metric;features%metric_function=>point;features%metric_matrix_function=>matrix
   features%n_clusters=clusters;features%linkage=linkage;features%compute_full_tree=full;features%compute_distances=.true.
   if(threshold>=0)features%distance_threshold=threshold
   if(allocated(model%connectivity))features%connectivity=model%connectivity
   if(allocated(model%connectivity_mask))features%connectivity_mask=model%connectivity_mask
   if(allocated(model%connectivity_csr))features%connectivity_csr=model%connectivity_csr
   features%connectivity_function=>model%connectivity_function
   call features%fit(x);z=features%transform(x);back=features%inverse_transform(z)
   write(*,'(*(i0,1x))')features%labels_
   write(*,'(*(i0,1x))')transpose(features%children_)
   write(*,'(*(es26.17e3,1x))')features%distances_
   write(*,'(*(i0,1x))')features%n_features_in_,features%n_leaves_,features%n_connected_components_,features%n_clusters_,merge(1,0,features%compute_full_tree_),merge(1,0,features%connectivity_completed_),matrix_calls,point_calls
   write(*,'(*(es26.17e3,1x))')transpose(z)
   write(*,'(*(es26.17e3,1x))')transpose(back)
  else
   call model%fit(x)
   write(*,'(*(i0,1x))')model%labels_
   write(*,'(*(i0,1x))')transpose(model%children_)
   write(*,'(*(es26.17e3,1x))')model%distances_
   write(*,'(*(i0,1x))')model%n_features_in_,model%n_leaves_,model%n_connected_components_,model%n_clusters_,merge(1,0,model%compute_full_tree_),merge(1,0,model%connectivity_completed_),matrix_calls,point_calls
   write(*,*);write(*,*)
  end if
  deallocate(x,g)
 end do
contains
 real(dp)function calculate(a,b)result(v)
  real(dp),intent(in)::a(:),b(:)
  integer::j
  v=0
  do j=1,size(a)
   if(variant==0)then;v=v+j*(a(j)-b(j))**2
   else;v=v+j*abs(a(j)-b(j));end if
  end do
  if(variant==0)v=sqrt(v)
  if(variant==1)v=v+2+.03_dp*a(1)-.02_dp*b(1)
  if(variant==2)v=v-3
 end function
 real(dp)function point(a,b)result(v)
  real(dp),intent(in)::a(:),b(:)
  point_calls=point_calls+1;v=calculate(a,b)
 end function
 function matrix(a)result(d)
  real(dp),intent(in)::a(:,:)
  real(dp),allocatable::d(:,:)
  integer::n,i,j
  matrix_calls=matrix_calls+1;n=size(a,1)
  if(variant==5)then;allocate(d(n,n+2));else;allocate(d(n,n));end if
  d=ieee_value(0._dp,ieee_quiet_nan)
  do i=1,n
   do j=1,n
    if(variant>=4.and.j<=i)cycle
    d(i,j)=calculate(a(i,:),a(j,:))
   end do
  end do
 end function
 function connect(a)result(graph)
  real(dp),intent(in)::a(:,:)
  type(composition_matrix)::graph
  graph%sparse=csr_from_dense(g)
 end function
end program
