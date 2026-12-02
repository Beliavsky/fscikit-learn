program reference_sparse_fitted_knn_graph_driver
 use sklearn_common,only:dp
 use sklearn_sparse,only:csr_matrix,csr_from_arrays
 use sklearn_neighbors,only:nearest_neighbors,kneighbors_classifier,kneighbors_regressor,kneighbors_graph
 implicit none
 type(nearest_neighbors)::nn
 type(kneighbors_classifier)::classifier
 type(kneighbors_regressor)::regressor
 type(csr_matrix)::x,g
 integer,allocatable::ptr(:),col(:)
 real(dp),allocatable::val(:)
 integer::n,p,nnz,k,same,ios,kind,i
 do
  read(*,*,iostat=ios)n,p,nnz,k,same
  if(ios/=0)exit
  allocate(ptr(n+1),col(nnz),val(nnz))
  read(*,*)ptr;read(*,*)col;read(*,*)val
  x=csr_from_arrays(n,p,ptr,col,val)
  nn%metric='cosine';nn%algorithm='brute';call nn%fit(x)
  classifier%metric='cosine';call classifier%fit(x,[(mod(i,2),i=1,n)])
  regressor%metric='cosine';call regressor%fit(x,[(real(i,dp),i=1,n)])
  do kind=1,3
   select case(kind)
   case(1);g=kneighbors_graph(nn,k,mode='distance',metric='cosine',include_self=same==1)
   case(2);g=kneighbors_graph(classifier,k,mode='distance',metric='cosine',include_self=same==1)
   case(3);g=kneighbors_graph(regressor,k,mode='distance',metric='cosine',include_self=same==1)
   end select
   print *,g%indptr
   print *,g%indices
   print *,g%data
  end do
  deallocate(ptr,col,val)
 end do
end program
