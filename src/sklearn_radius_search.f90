! sklearn 1.6.1 neighbor constructor/set_params contracts (retained BSD notice).
! Typed constructor copies and search adapters are original MIT contributions.
module sklearn_radius_search
 use sklearn_common,only:dp,require
 use sklearn_neighbors,only:radius_neighbors_classifier,radius_neighbors_regressor
 use sklearn_parameter_space,only:parameter_value
 use sklearn_distance_metrics,only:distance_metric
 use sklearn_neighbor_metric_params,only:neighbor_metric_parameters
 implicit none
 private
 public::set_radius_parameter,reset_radius_fit
contains
 subroutine set_radius_parameter(model,name,value,done)
  class(*),intent(inout)::model
  character(*),intent(in)::name
  type(parameter_value),intent(in)::value
  logical,intent(out)::done
  done=.true.
  select type(model)
  type is(radius_neighbors_classifier)
   call controls(name,value,model%radius,model%weights,model%metric,model%p,model%algorithm, &
    model%leaf_size,model%metric_params,model%metric_object,done)
   if(name=='outlier_label')then
    done=.true.
    if(allocated(model%outlier_labels))deallocate(model%outlier_labels)
    select case(value%kind)
    case(5);model%outlier_mode='error';model%allow_outliers=.false.
    case(4)
     call require(value%as_text()=='most_frequent','unknown radius outlier label string')
     model%outlier_mode='most_frequent'
    case(6);model%outlier_mode='label';model%outlier_labels=int(value%as_real_vector())
    case default;model%outlier_mode='label';model%outlier_label=value%as_integer()
    end select
   end if
  type is(radius_neighbors_regressor)
   call controls(name,value,model%radius,model%weights,model%metric,model%p,model%algorithm, &
    model%leaf_size,model%metric_params,model%metric_object,done)
  class default;done=.false.
  end select
 end subroutine
 subroutine controls(name,value,radius,weights,metric,p,algorithm,leaf,params,object,done)
  character(*),intent(in)::name
  type(parameter_value),intent(in)::value
  integer,intent(inout)::leaf
  real(dp),intent(inout)::radius
  character(*),intent(inout)::weights,metric,algorithm
  real(dp),intent(inout)::p
  type(neighbor_metric_parameters),intent(inout)::params
  type(distance_metric),allocatable,intent(inout)::object
  logical,intent(out)::done
  done=.true.
  select case(name)
  case('radius');radius=value%as_real()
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
 subroutine reset_radius_fit(model,handled)
  class(*),intent(inout)::model
  logical,intent(out)::handled
  handled=.true.
  select type(model)
  type is(radius_neighbors_classifier)
   block
    type(radius_neighbors_classifier)::fresh
    fresh%radius=model%radius;fresh%weights=model%weights;fresh%metric=model%metric;fresh%p=model%p
    fresh%algorithm=model%algorithm;fresh%leaf_size=model%leaf_size;fresh%metric_params=model%metric_params
    if(allocated(model%metric_object))fresh%metric_object=model%metric_object%parameter_copy()
    fresh%outlier_mode=model%outlier_mode;fresh%allow_outliers=model%allow_outliers
    fresh%outlier_label=model%outlier_label
    if(allocated(model%outlier_labels))fresh%outlier_labels=model%outlier_labels
    model=fresh
   end block
  type is(radius_neighbors_regressor)
   block
    type(radius_neighbors_regressor)::fresh
    fresh%radius=model%radius;fresh%weights=model%weights;fresh%metric=model%metric;fresh%p=model%p
    fresh%algorithm=model%algorithm;fresh%leaf_size=model%leaf_size;fresh%metric_params=model%metric_params
    if(allocated(model%metric_object))fresh%metric_object=model%metric_object%parameter_copy()
    model=fresh
   end block
  class default;handled=.false.
  end select
 end subroutine
end module
