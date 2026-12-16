! sklearn 1.6.1 MeanShift constructor contracts (BSD); typed adapters are MIT.
module sklearn_mean_shift_search
 use sklearn_cluster,only:mean_shift
 use sklearn_parameter_space,only:parameter_value
 use sklearn_common,only:require
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 implicit none
 private
 public::set_mean_shift_parameter
contains
 subroutine set_mean_shift_parameter(model,name,value,done)
  class(*),intent(inout)::model
  character(*),intent(in)::name
  type(parameter_value),intent(in)::value
  logical,intent(out)::done
  done=.true.
  select type(model)
  type is(mean_shift)
   select case(name)
   case('bandwidth')
    model%bandwidth=-1
    if(value%kind/=5)then
     model%bandwidth=value%as_real()
     call require(ieee_is_finite(model%bandwidth),'MeanShift typed bandwidth must be finite')
     call require(model%bandwidth>0,'MeanShift typed bandwidth must be positive or None')
    end if
   case('seeds')
    if(allocated(model%seeds))deallocate(model%seeds)
    if(value%kind/=5)model%seeds=value%as_real_matrix()
   case('bin_seeding');model%bin_seeding=value%as_logical()
   case('cluster_all');model%cluster_all=value%as_logical()
   case('min_bin_freq');model%min_bin_freq=value%as_integer()
   case('max_iter');model%max_iter=value%as_integer()
   case default;done=.false.
   end select
  class default;done=.false.
  end select
 end subroutine
end module
