program reference_agglomeration_connectivity
 use sklearn_common,only:dp,require
 use sklearn_cluster,only:agglomerative_clustering,feature_agglomeration
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_sparse,only:csr_from_dense
 implicit none
 type(agglomerative_clustering)::model
 type(feature_agglomeration)::features
 real(dp),allocatable::x(:,:),z(:,:),back(:,:)
 integer::n,p,feature,variant,clusters,i,j,ios,calls,distances
 real(dp)::threshold
 character(16)::linkage,full
 do
  read(*,*,iostat=ios)n,p,feature,variant,linkage,full,clusters,threshold,distances
  if(ios/=0)exit
  allocate(x(n,p));do i=1,n;read(*,*)x(i,:);end do
  calls=0
  model%linkage=linkage;model%metric='euclidean';if(linkage=='complete')model%metric='manhattan'
  model%compute_full_tree=full;model%n_clusters=clusters;model%compute_distances=distances==1
  model%connectivity_function=>connectivity
  if(allocated(model%distance_threshold))deallocate(model%distance_threshold)
  if(threshold>=0)model%distance_threshold=threshold
  if(feature==1)then
   features%linkage=model%linkage;features%metric=model%metric;features%compute_full_tree=full
   features%n_clusters=clusters;features%compute_distances=model%compute_distances;features%connectivity_function=>connectivity
   if(allocated(features%distance_threshold))deallocate(features%distance_threshold)
   if(threshold>=0)features%distance_threshold=threshold
   call features%fit(x);z=features%transform(x);back=features%inverse_transform(z)
   write(*,'(*(i0,1x))')features%labels_
   write(*,'(*(i0,1x))')transpose(features%children_)
   write(*,'(*(es26.17e3,1x))')features%distances_
   write(*,'(*(i0,1x))')features%n_features_in_,features%n_leaves_,features%n_connected_components_,features%n_clusters_,merge(1,0,features%compute_full_tree_),merge(1,0,features%connectivity_completed_),calls
   write(*,'(*(es26.17e3,1x))')transpose(z)
   write(*,'(*(es26.17e3,1x))')transpose(back)
  else
   call model%fit(x)
   write(*,'(*(i0,1x))')model%labels_
   write(*,'(*(i0,1x))')transpose(model%children_)
   write(*,'(*(es26.17e3,1x))')model%distances_
   write(*,'(*(i0,1x))')model%n_features_in_,model%n_leaves_,model%n_connected_components_,model%n_clusters_,merge(1,0,model%compute_full_tree_),merge(1,0,model%connectivity_completed_),calls
   write(*,*);write(*,*)
  end if
  deallocate(x)
 end do
contains
 function connectivity(data)result(graph)
  real(dp),intent(in)::data(:,:)
  type(composition_matrix)::graph
  real(dp),allocatable::g(:,:)
  integer::n,i,j
  calls=calls+1;n=size(data,1);allocate(g(n,n));g=0
  select case(variant)
  case(0)
   do i=1,n-1;g(i,i+1)=1;end do
  case(1)
   do i=1,n
    do j=i+1,n
     if(abs(data(i,1)-data(j,1))<.7_dp.or.j==i+1)g(i,j)=1
    end do
   end do
  case(2)
   do i=1,n-1
    if(i/=n/2)g(i,i+1)=1
   end do
  case(3)
  end select
  if(mod(variant,2)==0)then;graph%dense=g
  else;graph%sparse=csr_from_dense(g);end if
 end function
end program
