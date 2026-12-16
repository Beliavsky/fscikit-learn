! Fit/fit_transform-only manifold adapters (MIT); sklearn 1.6.1 Pipeline contracts.
! Existing estimator numerics retain their upstream BSD notices.
module sklearn_manifold_composition
 use sklearn_common,only:dp,require
 use sklearn_mds,only:mds
 use sklearn_tsne,only:tsne
 use sklearn_neighbor_metric_params,only:neighbor_metric_parameters
 use sklearn_spectral,only:spectral_embedding
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_parameter_space,only:parameter_value
 implicit none
 private
 public::manifold_fit_supported,fit_manifold_storage,reset_manifold_fit,set_manifold_parameter
contains
 logical function manifold_fit_supported(model)result(ok)
  class(*),intent(in)::model
  ok=.false.
  select type(model)
  type is(mds);ok=.true.
  type is(tsne);ok=.true.
  type is(spectral_embedding);ok=.true.
  end select
 end function
 function fit_manifold_storage(model,x,map,sample_weight)result(z)
  class(*),intent(inout)::model
  type(composition_matrix),intent(in)::x
  logical,intent(in)::map
  real(dp),optional,intent(in)::sample_weight(:)
  type(composition_matrix)::z
  call require(.not.present(sample_weight),'manifold estimator fit does not accept sample_weight')
  select type(model)
  type is(mds)
   call require(allocated(x%dense),'MDS fitting requires dense input')
   if(map)then
    z%dense=model%fit_transform(x%dense)
   else
    call model%fit(x%dense)
   end if
  type is(spectral_embedding)
   if(allocated(x%dense))then
    if(map)then
     z%dense=model%fit_transform(x%dense)
    else
     call model%fit(x%dense)
    end if
   else
    call require(allocated(x%sparse),'SpectralEmbedding input storage is unallocated')
    if(map)then
     z%dense=model%fit_transform(x%sparse)
    else
     call model%fit(x%sparse)
    end if
   end if
  type is(tsne)
   if(allocated(x%dense))then
    if(map)then
     z%dense=model%fit_transform(x%dense)
    else
     call model%fit(x%dense)
    end if
   else
    call require(allocated(x%sparse),'t-SNE input storage is unallocated')
    if(map)then
     z%dense=model%fit_transform(x%sparse)
    else
     call model%fit(x%sparse)
    end if
   end if
  class default
   call require(.false.,'unsupported fit-only manifold estimator')
  end select
 end function
 subroutine reset_manifold_fit(model,handled)
  class(*),intent(inout)::model
  logical,intent(out)::handled
  handled=.true.
  select type(model)
  type is(mds)
   block
    type(mds)::fresh
    fresh%n_components=model%n_components;fresh%n_init=model%n_init
    fresh%max_iter=model%max_iter;fresh%random_state=model%random_state
    fresh%metric=model%metric;fresh%eps=model%eps
    fresh%dissimilarity=model%dissimilarity;fresh%normalized_stress=model%normalized_stress
    model=fresh
   end block
  type is(spectral_embedding)
   block
    type(spectral_embedding)::fresh
    fresh%n_components=model%n_components;fresh%n_neighbors=model%n_neighbors
    fresh%gamma=model%gamma;fresh%affinity=model%affinity
    fresh%affinity_function=>model%affinity_function
    fresh%eigen_tol=model%eigen_tol;fresh%random_state=model%random_state
    fresh%eigen_solver=model%eigen_solver;model=fresh
   end block
  type is(tsne)
   block
    type(tsne)::fresh
    fresh%n_components=model%n_components;fresh%max_iter=model%max_iter
    fresh%n_iter_without_progress=model%n_iter_without_progress;fresh%random_state=model%random_state
    fresh%perplexity=model%perplexity;fresh%early_exaggeration=model%early_exaggeration
    fresh%learning_rate=model%learning_rate;fresh%min_grad_norm=model%min_grad_norm
    fresh%p=model%p;fresh%metric=model%metric;fresh%method=model%method;fresh%init=model%init
    fresh%metric_function=>model%metric_function
    fresh%metric_params=model%metric_params
    fresh%angle=model%angle
    if(allocated(model%init_embedding))fresh%init_embedding=model%init_embedding
    model=fresh
   end block
  class default
   handled=.false.
  end select
 end subroutine
 subroutine set_manifold_parameter(model,name,value,handled)
  class(*),intent(inout)::model
  character(*),intent(in)::name
  type(parameter_value),intent(in)::value
  logical,intent(out)::handled
  character(:),allocatable::text
  handled=.true.
  select type(model)
  type is(mds)
   select case(name)
   case('n_components');model%n_components=value%as_integer()
   case('n_init');model%n_init=value%as_integer()
   case('max_iter');model%max_iter=value%as_integer()
   case('random_state');model%random_state=value%as_integer()
   case('metric');model%metric=value%as_logical()
   case('eps');model%eps=value%as_real()
   case('dissimilarity')
    text=value%as_text()
    call require(len_trim(text)<=len(model%dissimilarity),'MDS dissimilarity parameter exceeds field width')
    model%dissimilarity=text
   case('normalized_stress')
    if(value%kind==3)then
     model%normalized_stress='false'
     if(value%as_logical())model%normalized_stress='true'
    else
     text=value%as_text();call require(text=='auto','MDS normalized_stress parameter must be logical or auto')
     model%normalized_stress=text
    end if
   case default
    call require(.false.,'unknown MDS parameter: '//name)
   end select
  type is(spectral_embedding)
   select case(name)
   case('n_components');model%n_components=value%as_integer()
   case('random_state');model%random_state=value%as_integer()
   case('n_neighbors')
    model%n_neighbors=0
    if(value%kind/=5)then
     model%n_neighbors=value%as_integer()
     call require(model%n_neighbors>0,'SpectralEmbedding n_neighbors parameter must be positive or None')
    end if
   case('gamma')
    model%gamma=-1
    if(value%kind/=5)then
     model%gamma=value%as_real()
     call require(model%gamma>=0,'SpectralEmbedding gamma parameter must be nonnegative or None')
    end if
   case('eigen_tol')
    if(value%kind==4)then
     text=value%as_text();call require(text=='auto','SpectralEmbedding eigen_tol text must be auto')
     model%eigen_tol=-1
    else
     model%eigen_tol=value%as_real()
     call require(model%eigen_tol>=0,'SpectralEmbedding eigen_tol parameter must be nonnegative or auto')
    end if
   case('eigen_solver')
    model%eigen_solver='arpack'
    if(value%kind/=5)then
     text=value%as_text();call require(len_trim(text)<=len(model%eigen_solver),'SpectralEmbedding eigen_solver parameter exceeds field width')
     model%eigen_solver=text
    end if
   case('affinity')
    nullify(model%affinity_function)
    if(value%kind==17)then
     call require(associated(value%affinity_function),'SpectralEmbedding affinity callback is unassociated')
     model%affinity_function=>value%affinity_function
    else
     text=value%as_text();call require(len_trim(text)<=len(model%affinity),'SpectralEmbedding affinity parameter exceeds field width')
     model%affinity=text
    end if
   case default
    call require(.false.,'unknown SpectralEmbedding parameter: '//name)
   end select
  type is(tsne)
   select case(name)
   case('n_components');model%n_components=value%as_integer()
   case('random_state');model%random_state=value%as_integer()
   case('max_iter')
    model%max_iter=1000
    if(value%kind/=5)model%max_iter=value%as_integer()
   case('n_iter_without_progress');model%n_iter_without_progress=value%as_integer()
   case('perplexity');model%perplexity=value%as_real()
   case('early_exaggeration');model%early_exaggeration=value%as_real()
   case('min_grad_norm');model%min_grad_norm=value%as_real()
   case('angle');model%angle=value%as_real()
   case('learning_rate')
    if(value%kind==4)then
     text=value%as_text();call require(text=='auto','t-SNE learning_rate text must be auto')
     model%learning_rate=-1
    else
     model%learning_rate=value%as_real()
     call require(model%learning_rate>0,'t-SNE learning_rate parameter must be positive or auto')
    end if
   case('metric_params')
    if(value%kind==5)then
     model%metric_params=neighbor_metric_parameters()
    else
     model%metric_params=value%as_neighbor_metric_parameters()
    end if
   case('metric')
    nullify(model%metric_function)
    if(value%kind==11)then
     call require(associated(value%callback),'t-SNE metric callback is unassociated')
     model%metric_function=>value%callback
    else
     text=value%as_text();call require(len_trim(text)<=len(model%metric),'t-SNE metric parameter exceeds field width')
     model%metric=text
    end if
   case('method')
    text=value%as_text();call require(len_trim(text)<=len(model%method),'t-SNE method parameter exceeds field width')
    model%method=text
   case('init')
    if(allocated(model%init_embedding))deallocate(model%init_embedding)
    if(value%kind==8)then
     model%init_embedding=value%as_real_matrix()
    else
     text=value%as_text();call require(len_trim(text)<=len(model%init),'t-SNE init parameter exceeds field width')
     model%init=text
    end if
   case default
    call require(.false.,'unknown t-SNE parameter: '//name)
   end select
  class default
   handled=.false.
  end select
 end subroutine
end module
