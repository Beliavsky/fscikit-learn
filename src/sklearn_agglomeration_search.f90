! sklearn 1.6.1 cluster/_agglomerative.py constructor/connectivity contracts (BSD).
! Typed owned graph parameters and callback dispatch are original MIT work.
module sklearn_agglomeration_search
 use sklearn_cluster,only:agglomerative_clustering,feature_agglomeration
 use sklearn_parameter_space,only:parameter_value
 use sklearn_common,only:require
 implicit none
 private
 public::set_agglomeration_parameter
contains
 subroutine set_agglomeration_parameter(model,name,value,done)
  class(*),intent(inout)::model
  character(*),intent(in)::name
  type(parameter_value),intent(in)::value
  logical,intent(out)::done
  done=.true.
  select type(model)
  type is(agglomerative_clustering)
   select case(name)
   case('connectivity')
    if(allocated(model%connectivity))deallocate(model%connectivity)
    if(allocated(model%connectivity_mask))deallocate(model%connectivity_mask)
    if(allocated(model%connectivity_csr))deallocate(model%connectivity_csr)
    nullify(model%connectivity_function)
    select case(value%kind)
    case(5)
    case(12)
     call require(associated(value%connectivity_callback),'parameter connectivity callback is unassociated')
     model%connectivity_function=>value%connectivity_callback
    case(13)
     call require(allocated(value%sparse),'parameter CSR matrix is unallocated')
     model%connectivity_csr=value%sparse
    case default;model%connectivity=value%as_real_matrix()
    end select
   case('n_clusters')
    model%n_clusters=0
    if(value%kind/=5)then
     model%n_clusters=value%as_integer();call require(model%n_clusters>=1,'agglomeration n_clusters must be positive or None')
    end if
   case('distance_threshold')
    if(allocated(model%distance_threshold))deallocate(model%distance_threshold)
    if(value%kind/=5)model%distance_threshold=value%as_real()
   case('linkage');model%linkage=value%as_text()
   case('metric')
    nullify(model%metric_function,model%metric_matrix_function)
    select case(value%kind)
    case(11);model%metric_function=>value%callback
    case(15);model%metric_matrix_function=>value%matrix_metric_function
    case default;model%metric=value%as_text()
    end select
   case('compute_distances');model%compute_distances=value%as_logical()
   case('compute_full_tree')
    if(value%kind==3)then
     model%compute_full_tree='false';if(value%as_logical())model%compute_full_tree='true'
    else
     call require(value%as_text()=='auto','compute_full_tree must be boolean or auto')
     model%compute_full_tree='auto'
    end if
   case default;done=.false.
   end select
  type is(feature_agglomeration)
   select case(name)
   case('connectivity')
    if(allocated(model%connectivity))deallocate(model%connectivity)
    if(allocated(model%connectivity_mask))deallocate(model%connectivity_mask)
    if(allocated(model%connectivity_csr))deallocate(model%connectivity_csr)
    nullify(model%connectivity_function)
    select case(value%kind)
    case(5)
    case(12)
     call require(associated(value%connectivity_callback),'parameter connectivity callback is unassociated')
     model%connectivity_function=>value%connectivity_callback
    case(13)
     call require(allocated(value%sparse),'parameter CSR matrix is unallocated')
     model%connectivity_csr=value%sparse
    case default;model%connectivity=value%as_real_matrix()
    end select
   case('pooling_func')
    call require(value%kind==14,'FeatureAgglomeration pooling_func must be a callable')
    call require(associated(value%pooling_function),'parameter pooling callback is unassociated')
    model%pooling_func='callable';model%pooling_function=>value%pooling_function
   case('n_clusters')
    model%n_clusters=0
    if(value%kind/=5)then
     model%n_clusters=value%as_integer();call require(model%n_clusters>=1,'agglomeration n_clusters must be positive or None')
    end if
   case('distance_threshold')
    if(allocated(model%distance_threshold))deallocate(model%distance_threshold)
    if(value%kind/=5)model%distance_threshold=value%as_real()
   case('linkage');model%linkage=value%as_text()
   case('metric')
    nullify(model%metric_function,model%metric_matrix_function)
    select case(value%kind)
    case(11);model%metric_function=>value%callback
    case(15);model%metric_matrix_function=>value%matrix_metric_function
    case default;model%metric=value%as_text()
    end select
   case('compute_distances');model%compute_distances=value%as_logical()
   case('compute_full_tree')
    if(value%kind==3)then
     model%compute_full_tree='false';if(value%as_logical())model%compute_full_tree='true'
    else
     call require(value%as_text()=='auto','compute_full_tree must be boolean or auto')
     model%compute_full_tree='auto'
    end if
   case default;done=.false.
   end select
  class default;done=.false.
  end select
 end subroutine
end module
