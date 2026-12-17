! sklearn 1.6.1 IsolationForest and Pipeline/model-selection contracts (BSD).
! Typed outlier capabilities, owned storage and clone adapters are MIT.
module sklearn_isolation_bridge
 use sklearn_common,only:dp,require
 use sklearn_isolation_forest,only:isolation_forest
 use sklearn_transformer_protocol,only:dense_transformer
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_parameter_space,only:parameter_value
 implicit none
 private
 public::isolation_leaf,outlier_supported,fit_isolation_storage,isolation_response
 public::reset_isolation,set_isolation_parameter
contains
 logical function isolation_leaf(model)result(ok)
  class(*),intent(in)::model
  ok=.false.
  select type(model)
  type is(isolation_forest);ok=.true.
  end select
 end function
 recursive logical function outlier_supported(model)result(ok)
  class(*),intent(in)::model
  ok=isolation_leaf(model)
  select type(model)
  class is(dense_transformer);ok=model%bridge_supports('outlier')
  end select
 end function
 subroutine fit_isolation_storage(model,x,sample_weight,labels)
  class(*),intent(inout)::model
  type(composition_matrix),intent(in)::x
  real(dp),optional,intent(in)::sample_weight(:)
  integer,allocatable,optional,intent(out)::labels(:)
  select type(model)
  type is(isolation_forest)
   if(allocated(x%dense))then
    if(present(labels))then
     labels=model%fit_predict(x%dense,sample_weight)
    else
     call model%fit(x%dense,sample_weight)
    end if
   else
    call require(allocated(x%sparse),'IsolationForest bridge input is unallocated')
    if(present(labels))then
     labels=model%fit_predict(x%sparse,sample_weight)
    else
     call model%fit(x%sparse,sample_weight)
    end if
   end if
  class default;call require(.false.,'unsupported isolation estimator')
  end select
 end subroutine
 function isolation_response(model,x,method)result(values)
  class(*),intent(in)::model
  type(composition_matrix),intent(in)::x
  character(*),intent(in)::method
  real(dp),allocatable::values(:)
  select type(model)
  type is(isolation_forest)
   if(allocated(x%dense))then
    select case(method)
    case('predict');values=real(model%predict(x%dense),dp)
    case('decision_function');values=model%decision_function(x%dense)
    case('score_samples');values=model%score_samples(x%dense)
    case default;call require(.false.,'IsolationForest has no requested response')
    end select
   else
    call require(allocated(x%sparse),'IsolationForest bridge input is unallocated')
    select case(method)
    case('predict');values=real(model%predict(x%sparse),dp)
    case('decision_function');values=model%decision_function(x%sparse)
    case('score_samples');values=model%score_samples(x%sparse)
    case default;call require(.false.,'IsolationForest has no requested response')
    end select
   end if
  class default;call require(.false.,'unsupported isolation estimator')
  end select
 end function
 subroutine reset_isolation(model,handled)
  class(*),intent(inout)::model
  logical,intent(out)::handled
  handled=.true.
  select type(model)
  type is(isolation_forest)
   if(allocated(model%estimators_))deallocate(model%estimators_)
   if(allocated(model%estimators_features_))deallocate(model%estimators_features_)
   if(allocated(model%estimators_samples_))deallocate(model%estimators_samples_)
   model%n_estimators_=0;model%n_features_in_=0;model%max_samples_=0;model%max_features_=0;model%offset_=-.5_dp
  class default;handled=.false.
  end select
 end subroutine
 subroutine set_isolation_parameter(model,name,value,handled)
  class(*),intent(inout)::model
  character(*),intent(in)::name
  type(parameter_value),intent(in)::value
  logical,intent(out)::handled
  handled=.true.
  select type(model)
  type is(isolation_forest)
   select case(name)
   case('n_estimators');model%n_estimators=value%as_integer()
   case('bootstrap');model%bootstrap=value%as_logical()
   case('warm_start');model%warm_start=value%as_logical()
   case('random_state');model%random_state=value%as_integer()
   case('max_samples')
    model%max_samples=0;model%max_samples_fraction=0
    select case(value%kind)
    case(1);model%max_samples_fraction=value%as_real()
    case(4);call require(value%as_text()=='auto','IsolationForest max_samples text must be auto')
    case default;model%max_samples=value%as_integer()
    end select
   case('max_features')
    model%max_features=0;model%max_features_fraction=0
    if(value%kind==1)then
     model%max_features_fraction=value%as_real()
    else
     model%max_features=value%as_integer()
    end if
   case('contamination')
    if(value%kind==4)then
     call require(value%as_text()=='auto','IsolationForest contamination text must be auto');model%contamination=-1
    else
     model%contamination=value%as_real()
    end if
   case default;handled=.false.
   end select
  class default;handled=.false.
  end select
 end subroutine
end module
