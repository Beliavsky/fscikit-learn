! sklearn 1.6.1 cluster/_spectral.py constructor controls (BSD); typed adapters MIT.
module sklearn_spectral_cluster_search
 use sklearn_common,only:dp,require
 use sklearn_cluster,only:spectral_clustering
 use sklearn_parameter_space,only:parameter_value
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 implicit none
 private
 public::set_spectral_cluster_parameter
contains
 subroutine set_spectral_cluster_parameter(model,name,value,done)
  class(*),intent(inout)::model
  character(*),intent(in)::name
  type(parameter_value),intent(in)::value
  logical,intent(out)::done
  done=.true.
  select type(model)
  type is(spectral_clustering)
   select case(name)
   case('n_clusters');model%n_clusters=value%as_integer()
   case('n_components')
    model%n_components=0
    if(value%kind/=5)then
     model%n_components=value%as_integer()
     call require(model%n_components>=1,'SpectralClustering n_components must be positive or None')
    end if
   case('n_neighbors');model%n_neighbors=value%as_integer()
   case('n_init');model%n_init=value%as_integer()
   case('random_state')
    call require(value%kind/=5,'native SpectralClustering random_state needs an integer')
    model%random_state=value%as_integer()
   case('gamma');model%gamma=value%as_real()
   case('degree');model%degree=value%as_real()
   case('coef0');model%coef0=value%as_real()
   case('assign_labels');model%assign_labels=value%as_text()
   case('affinity')
    nullify(model%affinity_function)
    if(value%kind==11)then
     call require(associated(value%callback),'SpectralClustering affinity callback is unassociated')
     model%affinity_function=>value%callback
    else
     model%affinity=value%as_text()
    end if
   case('eigen_solver')
    model%eigen_solver='arpack'
    if(value%kind/=5)model%eigen_solver=value%as_text()
   case('eigen_tol')
    model%eigen_tol=-1
    if(value%kind==4)then
     call require(value%as_text()=='auto','SpectralClustering eigen_tol string must be auto')
    else
     model%eigen_tol=value%as_real()
     call require(ieee_is_finite(model%eigen_tol),'SpectralClustering typed eigen_tol must be finite')
     call require(model%eigen_tol>=0,'SpectralClustering typed eigen_tol must be nonnegative or auto')
    end if
   case default;done=.false.
   end select
  class default;done=.false.
  end select
 end subroutine
end module
