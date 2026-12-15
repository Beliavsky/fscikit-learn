! sklearn 1.6.1 cluster/_dbscan.py constructor/set_params contracts (BSD).
! Typed native constructor dispatch is original MIT work; notices retained.
module sklearn_dbscan_search
 use sklearn_common,only:require
 use sklearn_dbscan,only:dbscan
 use sklearn_parameter_space,only:parameter_value
 use sklearn_neighbor_metric_params,only:neighbor_metric_parameters
 implicit none
 private
 public::set_dbscan_parameter
contains
 subroutine set_dbscan_parameter(model,name,value,done)
  class(*),intent(inout)::model
  character(*),intent(in)::name
  type(parameter_value),intent(in)::value
  logical,intent(out)::done
  done=.true.
  select type(model)
  type is(dbscan)
   select case(name)
   case('eps');model%eps=value%as_real()
   case('min_samples');model%min_samples=value%as_integer()
   case('leaf_size');model%leaf_size=value%as_integer()
   case('algorithm');model%algorithm=value%as_text()
   case('p')
    model%p_none=value%kind==5
    if(model%p_none)then;model%p=2
    else;model%p=value%as_real();end if
   case('metric_params')
    if(value%kind==5)then;model%metric_params=neighbor_metric_parameters()
    else;model%metric_params=value%as_neighbor_metric_parameters();end if
   case('metric')
    if(value%kind==11)then
     call require(associated(value%callback),'parameter metric callback is unassociated')
     model%metric_function=>value%callback
    else
     model%metric=value%as_text();nullify(model%metric_function)
    end if
   case default;done=.false.
   end select
  class default;done=.false.
  end select
 end subroutine
end module
