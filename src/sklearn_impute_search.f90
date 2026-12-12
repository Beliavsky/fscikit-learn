! sklearn 1.6.1 impute constructor contracts; original MIT typed adapters.
module sklearn_impute_search
 use sklearn_common,only:dp,require
 use sklearn_simple_impute,only:simple_imputer
 use sklearn_knn_impute,only:knn_imputer
 use sklearn_missing_indicator,only:missing_indicator
 use sklearn_iterative_impute,only:iterative_imputer,clone_iterative_parameters
 use sklearn_linear_model,only:bayesian_ridge
 use sklearn_parameter_space,only:parameter_value
 use,intrinsic::ieee_arithmetic,only:ieee_is_nan
 implicit none
 private
 public::reset_imputer_fit,set_imputer_parameter
contains
 subroutine reset_imputer_fit(model,handled)
  class(*),intent(inout)::model
  logical,intent(out)::handled
  handled=.true.
  select type(model)
  type is(iterative_imputer)
   model=clone_iterative_parameters(model)
  type is(simple_imputer)
   block
    type(simple_imputer)::fresh
    fresh%strategy=model%strategy;fresh%fill_value=model%fill_value
    fresh%missing_values=model%missing_values;fresh%add_indicator=model%add_indicator
    fresh%keep_empty_features=model%keep_empty_features;fresh%statistic=>model%statistic
    model=fresh
   end block
  type is(knn_imputer)
   block
    type(knn_imputer)::fresh
    fresh%n_neighbors=model%n_neighbors;fresh%weights=model%weights;fresh%metric=model%metric
    fresh%missing_values=model%missing_values;fresh%add_indicator=model%add_indicator
    fresh%keep_empty_features=model%keep_empty_features
    fresh%metric_function=>model%metric_function;fresh%weights_function=>model%weights_function
    model=fresh
   end block
  type is(missing_indicator)
   block
    type(missing_indicator)::fresh
    fresh%features=model%features;fresh%missing_values=model%missing_values
    fresh%error_on_new=model%error_on_new;model=fresh
   end block
  class default;handled=.false.
  end select
 end subroutine
 subroutine set_imputer_parameter(model,name,value,handled)
  class(*),intent(inout)::model
  character(*),intent(in)::name
  type(parameter_value),intent(in)::value
  logical,intent(out)::handled
  logical::known
  character(:),allocatable::text
  handled=.true.;known=.true.
  select type(model)
  type is(iterative_imputer)
   select case(name)
   case('max_iter');model%max_iter=value%as_integer()
   case('n_nearest_features')
    model%n_nearest_features=0
    if(value%kind/=5)then
     model%n_nearest_features=value%as_integer()
     call require(model%n_nearest_features>0,'IterativeImputer n_nearest_features parameter must be positive or None')
    end if
   case('random_state');model%random_state=value%as_integer()
   case('tol');model%tol=value%as_real()
   case('fill_value')
    model%fill_value=0
    if(value%kind/=5)model%fill_value=value%as_real()
   case('missing_values')
    model%missing_values=value%as_real();model%missing_is_nan=ieee_is_nan(model%missing_values)
   case('min_value')
    if(allocated(model%min_values))deallocate(model%min_values)
    if(value%kind==6)then
     model%min_values=value%as_real_vector()
    else
     model%min_value=value%as_real()
    end if
   case('max_value')
    if(allocated(model%max_values))deallocate(model%max_values)
    if(value%kind==6)then
     model%max_values=value%as_real_vector()
    else
     model%max_value=value%as_real()
    end if
   case('initial_strategy')
    text=value%as_text()
    call require(any(text==[character(16)::'mean','median','most_frequent','constant']),'unknown IterativeImputer initial_strategy parameter')
    model%initial_strategy=text
   case('imputation_order')
    text=value%as_text()
    call require(any(text==[character(16)::'ascending','descending','roman','arabic','random']),'unknown IterativeImputer imputation_order parameter')
    model%imputation_order=text
   case('skip_complete');model%skip_complete=value%as_logical()
   case('keep_empty_features');model%keep_empty_features=value%as_logical()
   case('add_indicator');model%add_indicator=value%as_logical()
   case('sample_posterior');model%sample_posterior=value%as_logical()
   case('estimator')
    call require(value%kind==5,'IterativeImputer estimator parameter accepts only None; configure native prototypes directly')
    if(allocated(model%base_estimator))deallocate(model%base_estimator)
    block
     type(bayesian_ridge)::fresh
     model%estimator=fresh
    end block
   case default;known=.false.
   end select
  type is(simple_imputer)
   select case(name)
   case('strategy')
    text=value%as_text()
    call require(any(text==[character(16)::'mean','median','most_frequent','constant']),'unknown SimpleImputer strategy parameter')
    model%strategy=text
   case('fill_value')
    model%fill_value=0
    if(value%kind/=5)model%fill_value=value%as_real()
   case('missing_values');model%missing_values=value%as_real()
   case('add_indicator');model%add_indicator=value%as_logical()
   case('keep_empty_features');model%keep_empty_features=value%as_logical()
   case default;known=.false.
   end select
  type is(knn_imputer)
   select case(name)
   case('n_neighbors');model%n_neighbors=value%as_integer()
   case('weights')
    text=value%as_text()
    call require(text=='uniform'.or.text=='distance','unknown KNNImputer weights parameter')
    model%weights=text
   case('metric')
    text=value%as_text();call require(text=='nan_euclidean','unknown KNNImputer metric parameter');model%metric=text
   case('missing_values');model%missing_values=value%as_real()
   case('add_indicator');model%add_indicator=value%as_logical()
   case('keep_empty_features');model%keep_empty_features=value%as_logical()
   case default;known=.false.
   end select
  type is(missing_indicator)
   select case(name)
   case('features')
    text=value%as_text();call require(text=='all'.or.text=='missing-only','unknown MissingIndicator features parameter');model%features=text
   case('missing_values');model%missing_values=value%as_real()
   case('error_on_new');model%error_on_new=value%as_logical()
   case default;known=.false.
   end select
  class default;handled=.false.
  end select
  if(handled)call require(known,'unknown imputer parameter: '//name)
 end subroutine
end module
