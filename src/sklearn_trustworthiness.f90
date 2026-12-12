! sklearn 1.6.1 manifold/_t_sne.py trustworthiness (BSD-3-Clause).
! Typed dense/CSR overloads and native ownership use MIT; see THIRD_PARTY_NOTICES.md.
module sklearn_trustworthiness
 use sklearn_common,only:dp,require
 use sklearn_sparse,only:csr_matrix
 use sklearn_pairwise_distances,only:pairwise_distances
 use sklearn_numpy_ordering,only:numpy_argsort
 use sklearn_neighbors,only:nearest_neighbors
 use,intrinsic::iso_fortran_env,only:int64
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_positive_inf
 implicit none
 private
 public::trustworthiness
 abstract interface
  function row_metric(x,y)result(value)
   import dp
   real(dp),intent(in)::x(:),y(:)
   real(dp)::value
  end function
 end interface
 interface trustworthiness
  module procedure trust_dd,trust_ds,trust_sd,trust_ss
  module procedure callback_dd,callback_ds,callback_sd,callback_ss
 end interface
contains
 subroutine controls(n,m,n_neighbors,k)
  integer,intent(in)::n,m
  integer,optional,intent(in)::n_neighbors
  integer,intent(out)::k
  k=5;if(present(n_neighbors))k=n_neighbors
  call require(n==m,'trustworthiness sample count mismatch')
  call require(k>=1.and.real(k,dp)<real(n,dp)/2,'trustworthiness requires 1 <= n_neighbors < n_samples/2')
 end subroutine
 function rank_score(distances,neighbors)result(value)
  real(dp),intent(inout)::distances(:,:)
  integer,intent(in)::neighbors(:,:)
  real(dp)::value
  integer,allocatable::order(:),ranks(:)
  integer::n,k,i,j
  integer(int64)::penalty
  n=size(distances,1);k=size(neighbors,2)
  call require(size(distances,2)==n,'trustworthiness original distances must be square')
  allocate(ranks(n));penalty=0
  do i=1,n
   distances(i,i)=ieee_value(0._dp,ieee_positive_inf)
   order=numpy_argsort(distances(i,:))
   do j=1,n
    ranks(order(j))=j
   end do
   do j=1,k
    penalty=penalty+max(0,ranks(neighbors(i,j))-k)
   end do
  end do
  value=1-real(penalty,dp)*(2/(real(n,dp)*k*(2*real(n,dp)-3*real(k,dp)-1)))
 end function
 function trust_dd(x,x_embedded,n_neighbors,metric,p)result(value)
  real(dp),intent(in)::x(:,:)
  real(dp),intent(in)::x_embedded(:,:)
  integer,optional,intent(in)::n_neighbors
  character(*),optional,intent(in)::metric
  real(dp),optional,intent(in)::p
  character(:),allocatable::selected
  real(dp)::value
  real(dp),allocatable::distances(:,:),embedded_distances(:,:)
  integer,allocatable::neighbors(:,:)
  integer::k
  type(nearest_neighbors)::search
  call controls(size(x,1),size(x_embedded,1),n_neighbors,k)
  selected='euclidean';if(present(metric))selected=metric
  if(selected=='minkowski')then
   distances=pairwise_distances(x,metric=selected,p=p)
  else
   distances=pairwise_distances(x,metric=selected)
  end if
  search%n_neighbors=k;call search%fit(x_embedded)
  call search%kneighbors(distances=embedded_distances,indices=neighbors)
  value=rank_score(distances,neighbors)
 end function
 function callback_dd(x,x_embedded,n_neighbors,metric)result(value)
  real(dp),intent(in)::x(:,:)
  real(dp),intent(in)::x_embedded(:,:)
  integer,optional,intent(in)::n_neighbors
  procedure(row_metric)::metric
  real(dp)::value
  real(dp),allocatable::distances(:,:),embedded_distances(:,:)
  integer,allocatable::neighbors(:,:)
  integer::k
  type(nearest_neighbors)::search
  call controls(size(x,1),size(x_embedded,1),n_neighbors,k)
  distances=pairwise_distances(x,metric=metric)
  search%n_neighbors=k;call search%fit(x_embedded)
  call search%kneighbors(distances=embedded_distances,indices=neighbors)
  value=rank_score(distances,neighbors)
 end function
 function trust_ds(x,x_embedded,n_neighbors,metric,p)result(value)
  real(dp),intent(in)::x(:,:)
  type(csr_matrix),intent(in)::x_embedded
  integer,optional,intent(in)::n_neighbors
  character(*),optional,intent(in)::metric
  real(dp),optional,intent(in)::p
  character(:),allocatable::selected
  real(dp)::value
  real(dp),allocatable::distances(:,:),embedded_distances(:,:)
  integer,allocatable::neighbors(:,:)
  integer::k
  type(nearest_neighbors)::search
  call controls(size(x,1),x_embedded%n_rows,n_neighbors,k)
  selected='euclidean';if(present(metric))selected=metric
  if(selected=='minkowski')then
   distances=pairwise_distances(x,metric=selected,p=p)
  else
   distances=pairwise_distances(x,metric=selected)
  end if
  search%n_neighbors=k;call search%fit(x_embedded)
  call search%kneighbors(distances=embedded_distances,indices=neighbors)
  value=rank_score(distances,neighbors)
 end function
 function callback_ds(x,x_embedded,n_neighbors,metric)result(value)
  real(dp),intent(in)::x(:,:)
  type(csr_matrix),intent(in)::x_embedded
  integer,optional,intent(in)::n_neighbors
  procedure(row_metric)::metric
  real(dp)::value
  real(dp),allocatable::distances(:,:),embedded_distances(:,:)
  integer,allocatable::neighbors(:,:)
  integer::k
  type(nearest_neighbors)::search
  call controls(size(x,1),x_embedded%n_rows,n_neighbors,k)
  distances=pairwise_distances(x,metric=metric)
  search%n_neighbors=k;call search%fit(x_embedded)
  call search%kneighbors(distances=embedded_distances,indices=neighbors)
  value=rank_score(distances,neighbors)
 end function
 function trust_sd(x,x_embedded,n_neighbors,metric,p)result(value)
  type(csr_matrix),intent(in)::x
  real(dp),intent(in)::x_embedded(:,:)
  integer,optional,intent(in)::n_neighbors
  character(*),optional,intent(in)::metric
  real(dp),optional,intent(in)::p
  character(:),allocatable::selected
  real(dp)::value
  real(dp),allocatable::distances(:,:),embedded_distances(:,:)
  integer,allocatable::neighbors(:,:)
  integer::k
  type(nearest_neighbors)::search
  call controls(x%n_rows,size(x_embedded,1),n_neighbors,k)
  selected='euclidean';if(present(metric))selected=metric
  call require(selected/='precomputed','trustworthiness CSR precomputed input is unsupported by sklearn 1.6.1')
  if(selected=='minkowski')then
   distances=pairwise_distances(x,metric=selected,p=p)
  else
   distances=pairwise_distances(x,metric=selected)
  end if
  search%n_neighbors=k;call search%fit(x_embedded)
  call search%kneighbors(distances=embedded_distances,indices=neighbors)
  value=rank_score(distances,neighbors)
 end function
 function callback_sd(x,x_embedded,n_neighbors,metric)result(value)
  type(csr_matrix),intent(in)::x
  real(dp),intent(in)::x_embedded(:,:)
  integer,optional,intent(in)::n_neighbors
  procedure(row_metric)::metric
  real(dp)::value
  real(dp),allocatable::distances(:,:),embedded_distances(:,:)
  integer,allocatable::neighbors(:,:)
  integer::k
  type(nearest_neighbors)::search
  call controls(x%n_rows,size(x_embedded,1),n_neighbors,k)
  distances=pairwise_distances(x,metric=metric)
  search%n_neighbors=k;call search%fit(x_embedded)
  call search%kneighbors(distances=embedded_distances,indices=neighbors)
  value=rank_score(distances,neighbors)
 end function
 function trust_ss(x,x_embedded,n_neighbors,metric,p)result(value)
  type(csr_matrix),intent(in)::x
  type(csr_matrix),intent(in)::x_embedded
  integer,optional,intent(in)::n_neighbors
  character(*),optional,intent(in)::metric
  real(dp),optional,intent(in)::p
  character(:),allocatable::selected
  real(dp)::value
  real(dp),allocatable::distances(:,:),embedded_distances(:,:)
  integer,allocatable::neighbors(:,:)
  integer::k
  type(nearest_neighbors)::search
  call controls(x%n_rows,x_embedded%n_rows,n_neighbors,k)
  selected='euclidean';if(present(metric))selected=metric
  call require(selected/='precomputed','trustworthiness CSR precomputed input is unsupported by sklearn 1.6.1')
  if(selected=='minkowski')then
   distances=pairwise_distances(x,metric=selected,p=p)
  else
   distances=pairwise_distances(x,metric=selected)
  end if
  search%n_neighbors=k;call search%fit(x_embedded)
  call search%kneighbors(distances=embedded_distances,indices=neighbors)
  value=rank_score(distances,neighbors)
 end function
 function callback_ss(x,x_embedded,n_neighbors,metric)result(value)
  type(csr_matrix),intent(in)::x
  type(csr_matrix),intent(in)::x_embedded
  integer,optional,intent(in)::n_neighbors
  procedure(row_metric)::metric
  real(dp)::value
  real(dp),allocatable::distances(:,:),embedded_distances(:,:)
  integer,allocatable::neighbors(:,:)
  integer::k
  type(nearest_neighbors)::search
  call controls(x%n_rows,x_embedded%n_rows,n_neighbors,k)
  distances=pairwise_distances(x,metric=metric)
  search%n_neighbors=k;call search%fit(x_embedded)
  call search%kneighbors(distances=embedded_distances,indices=neighbors)
  value=rank_score(distances,neighbors)
 end function
end module
