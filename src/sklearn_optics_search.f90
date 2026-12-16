! sklearn 1.6.1 cluster/_optics.py constructor contracts (retained BSD).
! Typed native parameter dispatch is original MIT work.
module sklearn_optics_search
 use sklearn_common,only:require
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_is_nan
 use sklearn_optics,only:optics
 use sklearn_parameter_space,only:parameter_value
 use sklearn_neighbor_metric_params,only:neighbor_metric_parameters
 implicit none
 private
 public::set_optics_parameter
contains
 subroutine set_optics_parameter(model,name,value,done)
  class(*),intent(inout)::model
  character(*),intent(in)::name
  type(parameter_value),intent(in)::value
  logical,intent(out)::done
  done=.true.
  select type(model)
  type is(optics)
   select case(name)
   case('metric')
    if(value%kind==11)then
     call require(associated(value%callback),'parameter metric callback is unassociated')
     model%metric_function=>value%callback
    else
     model%metric=value%as_text();nullify(model%metric_function)
    end if
   case('algorithm');model%algorithm=value%as_text()
   case('leaf_size');model%leaf_size=value%as_integer()
   case('metric_params')
    if(value%kind==5)then;model%metric_params=neighbor_metric_parameters()
    else;model%metric_params=value%as_neighbor_metric_parameters();end if
   case('p');model%p=value%as_real()
   case('max_eps');model%max_eps=value%as_real()
   case('eps')
    model%eps=-1
    if(value%kind/=5)then
     model%eps=value%as_real()
     call require(.not.ieee_is_nan(model%eps),'OPTICS eps must not be NaN')
     call require(model%eps>=0,'OPTICS eps must be nonnegative or None')
    end if
   case('xi');model%xi=value%as_real()
   case('predecessor_correction');model%predecessor_correction=value%as_logical()
   case('cluster_method');model%cluster_method=value%as_text()
   case('min_samples')
    model%min_samples_fraction=-1
    if(value%kind==1)then
     model%min_samples_fraction=value%as_real()
     call require(ieee_is_finite(model%min_samples_fraction),'OPTICS sample fraction must be finite')
     call require(model%min_samples_fraction>=0.and.model%min_samples_fraction<=1,'OPTICS sample fraction must be in [0,1]')
    else
     model%min_samples=value%as_integer();call require(model%min_samples>=2,'OPTICS min_samples must be at least two')
    end if
   case('min_cluster_size')
    model%min_cluster_fraction=-1;model%min_cluster_size=0
    if(value%kind==1)then
     model%min_cluster_fraction=value%as_real()
     call require(ieee_is_finite(model%min_cluster_fraction),'OPTICS cluster fraction must be finite')
     call require(model%min_cluster_fraction>=0.and.model%min_cluster_fraction<=1,'OPTICS cluster fraction must be in [0,1]')
    else if(value%kind/=5)then
     model%min_cluster_size=value%as_integer()
     call require(model%min_cluster_size>=2,'OPTICS min_cluster_size must be at least two or None')
    end if
   case default;done=.false.
   end select
  class default;done=.false.
  end select
 end subroutine
end module
