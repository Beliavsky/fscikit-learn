! sklearn 1.6.1 neighbors/_kde.py constructor controls (retained BSD notice).
! Typed native parameter dispatch is an original MIT contribution.
module sklearn_density_search
 use sklearn_common,only:dp
 use sklearn_density,only:kernel_density
 use sklearn_neighbor_metric_params,only:neighbor_metric_parameters
 use sklearn_parameter_space,only:parameter_value
 implicit none
 private
 public::set_density_parameter
contains
 subroutine set_density_parameter(model,name,value,done)
  class(*),intent(inout)::model
  character(*),intent(in)::name
  type(parameter_value),intent(in)::value
  logical,intent(out)::done
  done=.true.
  select type(model)
  type is(kernel_density)
   select case(name)
   case('bandwidth')
    if(value%kind==4)then;model%bandwidth_rule=value%as_text()
    else;model%bandwidth=value%as_real();model%bandwidth_rule='fixed';end if
   case('algorithm');model%algorithm=value%as_text()
   case('kernel');model%kernel=value%as_text()
   case('metric');model%metric=value%as_text()
   case('leaf_size');model%leaf_size=value%as_integer()
   case('atol');model%atol=value%as_real()
   case('rtol');model%rtol=value%as_real()
   case('breadth_first');model%breadth_first=value%as_logical()
   case('metric_params')
    if(value%kind==5)then;model%metric_params=neighbor_metric_parameters()
    else;model%metric_params=value%as_neighbor_metric_parameters();end if
   case default;done=.false.
   end select
  class default;done=.false.
  end select
 end subroutine
end module
