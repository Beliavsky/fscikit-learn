! Internal sklearn 1.6.1 KMeans-family constructor/search bridges (MIT adapters).
module sklearn_kmeans_search
 use sklearn_common,only:dp,require
 use sklearn_cluster,only:kmeans,mini_batch_kmeans,bisecting_kmeans
 use sklearn_parameter_space,only:parameter_value
 implicit none
 private
 public::kmeans_supported,reset_kmeans_fit,set_kmeans_parameter
 public::fit_kmeans_model,predict_kmeans_model,transform_kmeans_model,score_kmeans_model
contains
 logical function kmeans_supported(model)result(ok)
  class(*),intent(in)::model
  ok=.false.
  select type(model)
  type is(kmeans);ok=.true.
  type is(mini_batch_kmeans);ok=.true.
  type is(bisecting_kmeans);ok=.true.
  end select
 end function
 subroutine reset_kmeans_fit(model,handled)
  class(*),intent(inout)::model
  logical,intent(out)::handled
  handled=.true.
  select type(model)
  type is(kmeans)
   block
    type(kmeans)::fresh
    fresh%n_clusters=model%n_clusters
    fresh%n_init=model%n_init
    fresh%max_iter=model%max_iter
    fresh%random_state=model%random_state
    fresh%tol=model%tol
    fresh%init=model%init
    fresh%algorithm=model%algorithm
    if(allocated(model%initial_centers))fresh%initial_centers=model%initial_centers
    fresh%init_callback=>model%init_callback;fresh%init_csr_callback=>model%init_csr_callback
    model=fresh
   end block
  type is(mini_batch_kmeans)
   block
    type(mini_batch_kmeans)::fresh
    fresh%n_clusters=model%n_clusters
    fresh%max_iter=model%max_iter
    fresh%batch_size=model%batch_size
    fresh%n_init=model%n_init
    fresh%init_size=model%init_size
    fresh%random_state=model%random_state
    fresh%max_no_improvement=model%max_no_improvement
    fresh%init=model%init
    fresh%tol=model%tol
    fresh%reassignment_ratio=model%reassignment_ratio
    fresh%compute_labels=model%compute_labels
    if(allocated(model%initial_centers))fresh%initial_centers=model%initial_centers
    fresh%init_callback=>model%init_callback;fresh%init_csr_callback=>model%init_csr_callback
    model=fresh
   end block
  type is(bisecting_kmeans)
   block
    type(bisecting_kmeans)::fresh
    fresh%n_clusters=model%n_clusters
    fresh%n_init=model%n_init
    fresh%max_iter=model%max_iter
    fresh%random_state=model%random_state
    fresh%init=model%init
    fresh%bisecting_strategy=model%bisecting_strategy
    fresh%algorithm=model%algorithm
    fresh%tol=model%tol
    fresh%init_callback=>model%init_callback;fresh%init_csr_callback=>model%init_csr_callback
    model=fresh
   end block
  class default;handled=.false.
  end select
 end subroutine
 integer function restarts(value,allow_auto)result(n)
  type(parameter_value),intent(in)::value
  logical,intent(in)::allow_auto
  if(value%kind==4)then
   call require(allow_auto.and.value%as_text()=='auto','this KMeans n_init requires an integer')
   n=0
  else
   n=value%as_integer()
   call require(n>=1,'search n_init integers must be positive; use auto text where supported')
  end if
 end function
 subroutine set_kmeans_parameter(model,name,value,handled)
  class(*),intent(inout)::model
  character(*),intent(in)::name
  type(parameter_value),intent(in)::value
  logical,intent(out)::handled
  handled=.true.
  select type(model)
  type is(kmeans)
   select case(name)
   case('n_clusters');model%n_clusters=value%as_integer()
   case('n_init');model%n_init=restarts(value,.true.)
   case('max_iter');model%max_iter=value%as_integer()
   case('random_state');model%random_state=value%as_integer()
   case('tol');model%tol=value%as_real()
   case('init');model%init=value%as_text()
    if(allocated(model%initial_centers))deallocate(model%initial_centers)
   case('algorithm');model%algorithm=value%as_text()
   case default;handled=.false.
   end select
  type is(mini_batch_kmeans)
   select case(name)
   case('n_clusters');model%n_clusters=value%as_integer()
   case('max_iter');model%max_iter=value%as_integer()
   case('batch_size');model%batch_size=value%as_integer()
   case('n_init');model%n_init=restarts(value,.true.)
   case('init_size')
    if(value%kind==5)then
     model%init_size=0
    else
     model%init_size=value%as_integer()
     call require(model%init_size>=1,'search init_size must be positive or None')
    end if
   case('random_state');model%random_state=value%as_integer()
   case('max_no_improvement')
    if(value%kind==5)then
     model%max_no_improvement=-1
    else
     model%max_no_improvement=value%as_integer()
     call require(model%max_no_improvement>=0,'search max_no_improvement must be nonnegative or None')
    end if
   case('init');model%init=value%as_text()
    if(allocated(model%initial_centers))deallocate(model%initial_centers)
   case('tol');model%tol=value%as_real()
   case('reassignment_ratio');model%reassignment_ratio=value%as_real()
   case('compute_labels');model%compute_labels=value%as_logical()
   case default;handled=.false.
   end select
  type is(bisecting_kmeans)
   select case(name)
   case('n_clusters');model%n_clusters=value%as_integer()
   case('n_init');model%n_init=restarts(value,.false.)
   case('max_iter');model%max_iter=value%as_integer()
   case('random_state');model%random_state=value%as_integer()
   case('init');model%init=value%as_text()
   case('bisecting_strategy');model%bisecting_strategy=value%as_text()
   case('algorithm');model%algorithm=value%as_text()
   case('tol');model%tol=value%as_real()
   case default;handled=.false.
   end select
  class default;handled=.false.
  end select
 end subroutine
 subroutine fit_kmeans_model(model,x,sample_weight)
  class(*),intent(inout)::model
  real(dp),intent(in)::x(:,:)
  real(dp),optional,intent(in)::sample_weight(:)
  select type(model)
  type is(kmeans);call model%fit(x,sample_weight=sample_weight)
  type is(mini_batch_kmeans);call model%fit(x,sample_weight=sample_weight)
  type is(bisecting_kmeans);call model%fit(x,sample_weight=sample_weight)
  class default;call require(.false.,'unsupported KMeans search fit')
  end select
 end subroutine
 function predict_kmeans_model(model,x)result(values)
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:)
  integer,allocatable::values(:)
  select type(model)
  type is(kmeans);values=model%predict(x)
  type is(mini_batch_kmeans);values=model%predict(x)
  type is(bisecting_kmeans);values=model%predict(x)
  class default;call require(.false.,'unsupported KMeans search predict')
  end select
 end function
 function transform_kmeans_model(model,x)result(values)
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:)
  real(dp),allocatable::values(:,:)
  select type(model)
  type is(kmeans);values=model%transform(x)
  type is(mini_batch_kmeans);values=model%transform(x)
  type is(bisecting_kmeans);values=model%transform(x)
  class default;call require(.false.,'unsupported KMeans search transform')
  end select
 end function
 real(dp)function score_kmeans_model(model,x,sample_weight)result(value)
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:)
  real(dp),optional,intent(in)::sample_weight(:)
  value=0
  select type(model)
  type is(kmeans);value=model%score(x,sample_weight)
  type is(mini_batch_kmeans);value=model%score(x,sample_weight)
  type is(bisecting_kmeans);value=model%score(x,sample_weight)
  class default;call require(.false.,'unsupported KMeans search score')
  end select
 end function
end module
