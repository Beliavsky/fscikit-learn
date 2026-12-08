! Typed sklearn 1.6.1 mixture constructor cloning/search (BSD contracts, MIT adapters).
module sklearn_mixture_search
 use sklearn_common,only:require
 use sklearn_parameter_space,only:parameter_value
 use sklearn_mixture,only:gaussian_mixture,bayesian_gaussian_mixture
 implicit none
 private
 public::mixture_supported,reset_mixture_fit,set_mixture_parameter
contains
 logical function mixture_supported(model)result(ok)
  class(*),intent(in)::model
  ok=.false.
  select type(model)
  type is(gaussian_mixture);ok=.true.
  type is(bayesian_gaussian_mixture);ok=.true.
  end select
 end function
 subroutine reset_mixture_fit(model,handled)
  class(*),intent(inout)::model
  logical,intent(out)::handled
  handled=.true.
  select type(model)
  type is(gaussian_mixture)
   block
    type(gaussian_mixture)::fresh
    fresh%n_components=model%n_components
    fresh%max_iter=model%max_iter
    fresh%n_init=model%n_init
    fresh%random_state=model%random_state
    fresh%tol=model%tol
    fresh%reg_covar=model%reg_covar
    fresh%covariance_type=model%covariance_type
    fresh%init_params=model%init_params
    fresh%warm_start=model%warm_start
    if(allocated(model%weights_init))fresh%weights_init=model%weights_init
    if(allocated(model%means_init))fresh%means_init=model%means_init
    if(allocated(model%precisions_init))fresh%precisions_init=model%precisions_init
    model=fresh
   end block
  type is(bayesian_gaussian_mixture)
   block
    type(bayesian_gaussian_mixture)::fresh
    fresh%n_components=model%n_components
    fresh%max_iter=model%max_iter
    fresh%n_init=model%n_init
    fresh%random_state=model%random_state
    fresh%tol=model%tol
    fresh%reg_covar=model%reg_covar
    fresh%covariance_type=model%covariance_type
    fresh%init_params=model%init_params
    fresh%warm_start=model%warm_start
    fresh%weight_concentration_prior=model%weight_concentration_prior
    fresh%mean_precision_prior=model%mean_precision_prior
    fresh%degrees_of_freedom_prior=model%degrees_of_freedom_prior
    fresh%weight_concentration_prior_type=model%weight_concentration_prior_type
    if(allocated(model%mean_prior))fresh%mean_prior=model%mean_prior
    if(allocated(model%covariance_prior))fresh%covariance_prior=model%covariance_prior
    model=fresh
   end block
  class default;handled=.false.
  end select
 end subroutine
 subroutine set_mixture_parameter(model,name,value,handled)
  class(*),intent(inout)::model
  character(*),intent(in)::name
  type(parameter_value),intent(in)::value
  logical,intent(out)::handled
  handled=.true.
  select type(model)
  type is(gaussian_mixture)
   select case(name)
   case('n_components');model%n_components=value%as_integer()
   case('max_iter');model%max_iter=value%as_integer()
   case('n_init');model%n_init=value%as_integer()
   case('random_state');model%random_state=value%as_integer()
   case('tol');model%tol=value%as_real()
   case('reg_covar');model%reg_covar=value%as_real()
   case('covariance_type');model%covariance_type=value%as_text()
   case('init_params');model%init_params=value%as_text()
   case('warm_start');model%warm_start=value%as_logical()
   case('weights_init')
    if(value%kind==5)then
     if(allocated(model%weights_init))deallocate(model%weights_init)
    else
     model%weights_init=value%as_real_vector()
    end if
   case('means_init')
    call require(value%kind==5,'mixture search means_init replacement supports only None; configure arrays on prototype')
    if(allocated(model%means_init))deallocate(model%means_init)
   case('precisions_init')
    call require(value%kind==5,'mixture search precisions_init replacement supports only None; configure arrays on prototype')
    if(allocated(model%precisions_init))deallocate(model%precisions_init)
   case default;handled=.false.
   end select
  type is(bayesian_gaussian_mixture)
   select case(name)
   case('n_components');model%n_components=value%as_integer()
   case('max_iter');model%max_iter=value%as_integer()
   case('n_init');model%n_init=value%as_integer()
   case('random_state');model%random_state=value%as_integer()
   case('tol');model%tol=value%as_real()
   case('reg_covar');model%reg_covar=value%as_real()
   case('covariance_type');model%covariance_type=value%as_text()
   case('init_params');model%init_params=value%as_text()
   case('warm_start');model%warm_start=value%as_logical()
   case('weight_concentration_prior_type');model%weight_concentration_prior_type=value%as_text()
   case('weight_concentration_prior')
    if(value%kind==5)then
     model%weight_concentration_prior=0
    else
     model%weight_concentration_prior=value%as_real()
     call require(model%weight_concentration_prior>0,'mixture search weight_concentration_prior must be positive or None')
    end if
   case('degrees_of_freedom_prior')
    if(value%kind==5)then
     model%degrees_of_freedom_prior=0
    else
     model%degrees_of_freedom_prior=value%as_real()
     call require(model%degrees_of_freedom_prior>0,'mixture search degrees_of_freedom_prior must be positive or None')
    end if
   case('mean_precision_prior')
    if(value%kind==5)then
     model%mean_precision_prior=1
    else
     model%mean_precision_prior=value%as_real()
    end if
   case('mean_prior')
    if(value%kind==5)then
     if(allocated(model%mean_prior))deallocate(model%mean_prior)
    else
     model%mean_prior=value%as_real_vector()
    end if
   case('covariance_prior')
    call require(value%kind==5,'mixture search covariance_prior replacement supports only None; configure arrays on prototype')
    if(allocated(model%covariance_prior))deallocate(model%covariance_prior)
   case default;handled=.false.
   end select
  class default;handled=.false.
  end select
 end subroutine
end module
