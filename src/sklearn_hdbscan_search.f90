! sklearn 1.6.1 cluster/_hdbscan/hdbscan.py constructor contracts (BSD).
! Typed constructor dispatch is original MIT work; notices are retained.
module sklearn_hdbscan_search
 use sklearn_common,only:require
 use sklearn_hdbscan,only:hdbscan
 use sklearn_parameter_space,only:parameter_value
 use sklearn_neighbor_metric_params,only:neighbor_metric_parameters
 implicit none
 private
 public::set_hdbscan_parameter
contains
 subroutine set_hdbscan_parameter(model,name,value,done)
  class(*),intent(inout)::model
  character(*),intent(in)::name
  type(parameter_value),intent(in)::value
  logical,intent(out)::done
  done=.true.
  select type(model)
  type is(hdbscan)
   select case(name)
   case('metric')
    if(value%kind==11)then
     call require(associated(value%callback),'parameter metric callback is unassociated')
     model%metric_function=>value%callback
    else
     model%metric=value%as_text();nullify(model%metric_function)
    end if
   case('metric_params')
    if(value%kind==5)then;model%metric_params=neighbor_metric_parameters()
    else;model%metric_params=value%as_neighbor_metric_parameters();end if
   case('min_cluster_size')
    model%min_cluster_size=value%as_integer();call require(model%min_cluster_size>=2,'HDBSCAN min_cluster_size must be at least two')
   case('min_samples')
    model%min_samples=0
    if(value%kind/=5)then
     model%min_samples=value%as_integer();call require(model%min_samples>=1,'HDBSCAN min_samples must be positive or None')
    end if
   case('max_cluster_size')
    model%max_cluster_size=0
    if(value%kind/=5)then
     model%max_cluster_size=value%as_integer();call require(model%max_cluster_size>=1,'HDBSCAN max_cluster_size must be positive or None')
    end if
   case('alpha');model%alpha=value%as_real()
   case('cluster_selection_epsilon');model%cluster_selection_epsilon=value%as_real()
   case('cluster_selection_method');model%cluster_selection_method=value%as_text()
   case('allow_single_cluster');model%allow_single_cluster=value%as_logical()
   case('store_centers')
    model%store_centers='none'
    if(value%kind/=5)then
     call require(any(value%as_text()==[character(16)::'centroid','medoid','both']),'HDBSCAN store_centers must be centroid, medoid, both or None')
     model%store_centers=value%as_text()
    end if
   case('algorithm');call require(value%as_text()=='brute','native HDBSCAN currently implements only the brute backend')
   case default;done=.false.
   end select
  class default;done=.false.
  end select
 end subroutine
end module
