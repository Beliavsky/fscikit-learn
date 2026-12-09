! Internal dense/CSR KMeans composition bridges; original MIT adapters.
module sklearn_kmeans_composition
 use sklearn_common,only:dp,require
 use sklearn_cluster,only:kmeans,mini_batch_kmeans,bisecting_kmeans
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_feature_extraction,only:feature_string
 use sklearn_kmeans_search,only:kmeans_supported,reset_kmeans_fit
 implicit none
 private
 public::kmeans_supported,reset_kmeans_fit,kmeans_fitted,kmeans_features,kmeans_names
 public::fit_kmeans_storage,fit_map_kmeans_storage,labels_kmeans_storage,map_kmeans_storage,score_kmeans_storage
contains
 logical function kmeans_fitted(model)result(ok)
  class(*),intent(in)::model
  ok=.false.
  select type(model)
  type is(kmeans);ok=allocated(model%cluster_centers_)
  type is(mini_batch_kmeans);ok=allocated(model%cluster_centers_)
  type is(bisecting_kmeans);ok=allocated(model%cluster_centers_)
  end select
 end function
 integer function kmeans_features(model)result(n)
  class(*),intent(in)::model
  n=0
  select type(model)
  type is(kmeans);n=model%n_features_in_
  type is(mini_batch_kmeans);n=model%n_features_in_
  type is(bisecting_kmeans);n=model%n_features_in_
  end select
 end function
 function kmeans_names(model,input)result(names)
  class(*),intent(in)::model
  type(feature_string),intent(in)::input(:)
  type(feature_string),allocatable::names(:)
  character(:),allocatable::prefix
  character(32)::index
  integer::n,i
  call require(kmeans_fitted(model),'KMeans feature names require fitting')
  call require(size(input)==kmeans_features(model),'KMeans input_features length mismatch')
  n=0
  select type(model)
  type is(kmeans);n=model%n_clusters;prefix='kmeans'
  type is(mini_batch_kmeans);n=model%n_clusters;prefix='minibatchkmeans'
  type is(bisecting_kmeans);n=model%n_clusters;prefix='bisectingkmeans'
  end select
  allocate(names(n))
  do i=1,n
   write(index,'(i0)')i-1;names(i)%text=prefix//trim(index)
  end do
 end function
 subroutine fit_kmeans_storage(model,x,sample_weight,training_labels)
  class(*),intent(inout)::model
  type(composition_matrix),intent(in)::x
  real(dp),optional,intent(in)::sample_weight(:)
  integer,allocatable,optional,intent(out)::training_labels(:)
  select type(model)
  type is(kmeans)
   if(allocated(x%dense))then
    if(present(training_labels))then
     training_labels=model%fit_predict(x%dense,sample_weight=sample_weight)
    else
     call model%fit(x%dense,sample_weight=sample_weight)
    end if
   else
    if(present(training_labels))then
     training_labels=model%fit_predict(x%sparse,sample_weight=sample_weight)
    else
     call model%fit(x%sparse,sample_weight=sample_weight)
    end if
   end if
  type is(mini_batch_kmeans)
   if(allocated(x%dense))then
    if(present(training_labels))then
     training_labels=model%fit_predict(x%dense,sample_weight=sample_weight)
    else
     call model%fit(x%dense,sample_weight=sample_weight)
    end if
   else
    if(present(training_labels))then
     training_labels=model%fit_predict(x%sparse,sample_weight=sample_weight)
    else
     call model%fit(x%sparse,sample_weight=sample_weight)
    end if
   end if
  type is(bisecting_kmeans)
   if(allocated(x%dense))then
    if(present(training_labels))then
     training_labels=model%fit_predict(x%dense,sample_weight=sample_weight)
    else
     call model%fit(x%dense,sample_weight=sample_weight)
    end if
   else
    if(present(training_labels))then
     training_labels=model%fit_predict(x%sparse,sample_weight=sample_weight)
    else
     call model%fit(x%sparse,sample_weight=sample_weight)
    end if
   end if
  class default;call require(.false.,'unsupported KMeans composition fit')
  end select
 end subroutine
 function fit_map_kmeans_storage(model,x,sample_weight)result(values)
  class(*),intent(inout)::model
  type(composition_matrix),intent(in)::x
  real(dp),optional,intent(in)::sample_weight(:)
  real(dp),allocatable::values(:,:)
  select type(model)
  type is(kmeans)
   if(allocated(x%dense))then
    values=model%fit_transform(x%dense,sample_weight=sample_weight)
   else
    values=model%fit_transform(x%sparse,sample_weight=sample_weight)
   end if
  type is(mini_batch_kmeans)
   if(allocated(x%dense))then
    values=model%fit_transform(x%dense,sample_weight=sample_weight)
   else
    values=model%fit_transform(x%sparse,sample_weight=sample_weight)
   end if
  type is(bisecting_kmeans)
   if(allocated(x%dense))then
    values=model%fit_transform(x%dense,sample_weight=sample_weight)
   else
    values=model%fit_transform(x%sparse,sample_weight=sample_weight)
   end if
  class default;call require(.false.,'unsupported KMeans composition fit_transform')
  end select
 end function
 function map_kmeans_storage(model,x)result(values)
  class(*),intent(in)::model
  type(composition_matrix),intent(in)::x
  real(dp),allocatable::values(:,:)
  select type(model)
  type is(kmeans)
   if(allocated(x%dense))then
    values=model%transform(x%dense)
   else
    values=model%transform(x%sparse)
   end if
  type is(mini_batch_kmeans)
   if(allocated(x%dense))then
    values=model%transform(x%dense)
   else
    values=model%transform(x%sparse)
   end if
  type is(bisecting_kmeans)
   if(allocated(x%dense))then
    values=model%transform(x%dense)
   else
    values=model%transform(x%sparse)
   end if
  class default;call require(.false.,'unsupported KMeans composition transform')
  end select
 end function
 function labels_kmeans_storage(model,x)result(values)
  class(*),intent(in)::model
  type(composition_matrix),intent(in)::x
  integer,allocatable::values(:)
  select type(model)
  type is(kmeans)
   if(allocated(x%dense))then
    values=model%predict(x%dense)
   else
    values=model%predict(x%sparse)
   end if
  type is(mini_batch_kmeans)
   if(allocated(x%dense))then
    values=model%predict(x%dense)
   else
    values=model%predict(x%sparse)
   end if
  type is(bisecting_kmeans)
   if(allocated(x%dense))then
    values=model%predict(x%dense)
   else
    values=model%predict(x%sparse)
   end if
  class default;call require(.false.,'unsupported KMeans composition predict')
  end select
 end function
 real(dp)function score_kmeans_storage(model,x,sample_weight)result(value)
  class(*),intent(in)::model
  type(composition_matrix),intent(in)::x
  real(dp),optional,intent(in)::sample_weight(:)
  value=0
  select type(model)
  type is(kmeans)
   if(allocated(x%dense))then
    value=model%score(x%dense,sample_weight)
   else
    value=model%score(x%sparse,sample_weight)
   end if
  type is(mini_batch_kmeans)
   if(allocated(x%dense))then
    value=model%score(x%dense,sample_weight)
   else
    value=model%score(x%sparse,sample_weight)
   end if
  type is(bisecting_kmeans)
   if(allocated(x%dense))then
    value=model%score(x%dense,sample_weight)
   else
    value=model%score(x%sparse,sample_weight)
   end if
  class default;call require(.false.,'unsupported KMeans composition score')
  end select
 end function
end module
