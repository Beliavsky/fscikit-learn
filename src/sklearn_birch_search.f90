! sklearn 1.6.1 Birch constructor contracts (BSD); typed adapters are MIT.
module sklearn_birch_search
 use sklearn_cluster,only:birch
 use sklearn_parameter_space,only:parameter_value
 use sklearn_common,only:require
 implicit none
 private
 public::set_birch_parameter
contains
 subroutine set_birch_parameter(model,name,value,done)
  class(*),intent(inout)::model
  character(*),intent(in)::name
  type(parameter_value),intent(in)::value
  logical,intent(out)::done
  done=.true.
  select type(model)
  type is(birch)
   select case(name)
   case('threshold');model%threshold=value%as_real()
   case('branching_factor');model%branching_factor=value%as_integer()
   case('compute_labels');model%compute_labels=value%as_logical()
   case('n_clusters')
    if(allocated(model%n_clusters_estimator))deallocate(model%n_clusters_estimator)
    if(value%kind==16)then
     call require(allocated(value%clusterer),'parameter clusterer box is unallocated')
     model%n_clusters_estimator=value%clusterer%constructor_copy()
    else if(value%kind==5)then
     model%n_clusters=0
    else
     model%n_clusters=value%as_integer();call require(model%n_clusters>=1,'BIRCH n_clusters must be positive or None')
    end if
   case default;done=.false.
   end select
  class default;done=.false.
  end select
 end subroutine
end module
