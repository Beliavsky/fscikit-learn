! sklearn 1.6.1 AffinityPropagation constructor contracts (BSD); adapters are MIT.
module sklearn_affinity_search
 use sklearn_common,only:dp,require
 use sklearn_cluster,only:affinity_propagation
 use sklearn_parameter_space,only:parameter_value
 implicit none
 private
 public::set_affinity_parameter
contains
 subroutine set_affinity_parameter(model,name,value,done)
  class(*),intent(inout)::model
  character(*),intent(in)::name
  type(parameter_value),intent(in)::value
  logical,intent(out)::done
  real(dp),allocatable::matrix(:,:)
  done=.true.
  select type(model)
  type is(affinity_propagation)
   select case(name)
   case('damping');model%damping=value%as_real()
   case('max_iter');model%max_iter=value%as_integer()
   case('convergence_iter');model%convergence_iter=value%as_integer()
   case('affinity');model%affinity=value%as_text()
   case('random_state')
    call require(value%kind/=5,'native AffinityPropagation random_state needs an integer; shared RNG uses fit random_state_stream')
    model%random_state=value%as_integer()
   case('preference')
    if(allocated(model%preference_values))deallocate(model%preference_values)
    model%preference=huge(1._dp)
    select case(value%kind)
    case(5)
    case(6);model%preference_values=value%as_real_vector()
    case(8)
     matrix=value%as_real_matrix();model%preference_values=reshape(transpose(matrix),[size(matrix)])
    case default;model%preference_values=[value%as_real()]
    end select
   case default;done=.false.
   end select
  class default;done=.false.
  end select
 end subroutine
end module
