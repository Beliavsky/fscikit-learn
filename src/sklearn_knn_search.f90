! sklearn 1.6.1 neighbor constructor/set_params contracts (retained BSD notice).
! Typed constructor copies and search adapters are original MIT contributions.
module sklearn_knn_search
 use sklearn_common,only:dp
 use sklearn_neighbors,only:kneighbors_classifier,kneighbors_regressor
 use sklearn_parameter_space,only:parameter_value
 use sklearn_distance_metrics,only:distance_metric
 use sklearn_neighbor_metric_params,only:neighbor_metric_parameters
 implicit none
 private
 public::set_knn_parameter,reset_knn_fit
contains
 subroutine set_knn_parameter(model,name,value,done)
  class(*),intent(inout)::model
  character(*),intent(in)::name
  type(parameter_value),intent(in)::value
  logical,intent(out)::done
  done=.true.
  select type(model)
  type is(kneighbors_classifier)
   call controls(name,value,model%n_neighbors,model%weights,model%metric,model%p,model%algorithm, &
    model%leaf_size,model%metric_params,model%metric_object,done)
  type is(kneighbors_regressor)
   call controls(name,value,model%n_neighbors,model%weights,model%metric,model%p,model%algorithm, &
    model%leaf_size,model%metric_params,model%metric_object,done)
  class default;done=.false.
  end select
 end subroutine
 subroutine controls(name,value,k,weights,metric,p,algorithm,leaf,params,object,done)
  character(*),intent(in)::name
  type(parameter_value),intent(in)::value
  integer,intent(inout)::k,leaf
  character(*),intent(inout)::weights,metric,algorithm
  real(dp),intent(inout)::p
  type(neighbor_metric_parameters),intent(inout)::params
  type(distance_metric),allocatable,intent(inout)::object
  logical,intent(out)::done
  done=.true.
  select case(name)
  case('n_neighbors');k=value%as_integer()
  case('weights');weights=value%as_text()
  case('p');p=value%as_real()
  case('algorithm');algorithm=value%as_text()
  case('leaf_size');leaf=value%as_integer()
  case('metric')
   if(value%kind==9)then
    object=value%as_distance_metric()
   else
    metric=value%as_text()
    if(allocated(object))deallocate(object)
   end if
  case('metric_params')
   if(value%kind==5)then;params=neighbor_metric_parameters()
   else;params=value%as_neighbor_metric_parameters();end if
  case default;done=.false.
  end select
 end subroutine
 subroutine reset_knn_fit(model,handled)
  class(*),intent(inout)::model
  logical,intent(out)::handled
  handled=.true.
  select type(model)
  type is(kneighbors_classifier)
   block
    type(kneighbors_classifier)::fresh
    fresh%n_neighbors=model%n_neighbors;fresh%weights=model%weights;fresh%metric=model%metric;fresh%p=model%p
    fresh%algorithm=model%algorithm;fresh%leaf_size=model%leaf_size;fresh%metric_params=model%metric_params
    if(allocated(model%metric_object))fresh%metric_object=model%metric_object%parameter_copy()
    model=fresh
   end block
  type is(kneighbors_regressor)
   block
    type(kneighbors_regressor)::fresh
    fresh%n_neighbors=model%n_neighbors;fresh%weights=model%weights;fresh%metric=model%metric;fresh%p=model%p
    fresh%algorithm=model%algorithm;fresh%leaf_size=model%leaf_size;fresh%metric_params=model%metric_params
    if(allocated(model%metric_object))fresh%metric_object=model%metric_object%parameter_copy()
    model=fresh
   end block
  class default;handled=.false.
  end select
 end subroutine
end module
