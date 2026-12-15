! Typed sklearn 1.6.1 BaseEstimator/set_params graph adapters (MIT).
! Functional contracts retain the sklearn BSD attribution in THIRD_PARTY_NOTICES.
module sklearn_neighbor_graph_search
 use sklearn_common,only:dp
 use sklearn_neighbor_graph,only:kneighbors_transformer,radius_neighbors_transformer
 use sklearn_distance_metrics,only:distance_metric
 use sklearn_neighbor_metric_params,only:neighbor_metric_parameters
 use sklearn_parameter_space,only:parameter_value
 implicit none
 private
 public::set_neighbor_graph_parameter
contains
 subroutine set_neighbor_graph_parameter(model,name,value,done)
  class(*),intent(inout)::model
  character(*),intent(in)::name
  type(parameter_value),intent(in)::value
  logical,intent(out)::done
  done=.true.
  select type(model)
  type is(kneighbors_transformer)
   if(name=='n_neighbors')then
    model%n_neighbors=value%as_integer()
   else
    call common(name,value,model%mode,model%metric,model%p,model%algorithm,model%leaf_size, &
     model%metric_params,model%metric_object,done)
   end if
  type is(radius_neighbors_transformer)
   if(name=='radius')then
    model%radius=value%as_real()
   else
    call common(name,value,model%mode,model%metric,model%p,model%algorithm,model%leaf_size, &
     model%metric_params,model%metric_object,done)
   end if
  class default
   done=.false.
  end select
 end subroutine
 subroutine common(name,value,mode,metric,p,algorithm,leaf_size,parameters,object,done)
  character(*),intent(in)::name
  type(parameter_value),intent(in)::value
  character(*),intent(inout)::mode,metric,algorithm
  real(dp),intent(inout)::p
  integer,intent(inout)::leaf_size
  type(neighbor_metric_parameters),intent(inout)::parameters
  type(distance_metric),allocatable,intent(inout)::object
  logical,intent(out)::done
  done=.true.
  select case(name)
  case('mode');mode=value%as_text()
  case('p');p=value%as_real()
  case('algorithm');algorithm=value%as_text()
  case('leaf_size');leaf_size=value%as_integer()
  case('metric')
   if(value%kind==9)then
    object=value%as_distance_metric()
   else
    metric=value%as_text()
    if(allocated(object))deallocate(object)
   end if
  case('metric_params')
   if(value%kind==5)then
    parameters=neighbor_metric_parameters()
   else
    parameters=value%as_neighbor_metric_parameters()
   end if
  case default;done=.false.
  end select
 end subroutine
end module
