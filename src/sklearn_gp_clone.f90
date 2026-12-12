! Parameter-only Gaussian-process copies follow sklearn.base.clone (BSD notice retained).
! Typed storage and clone routing are original MIT integration.
module sklearn_gp_clone
 use sklearn_gaussian_process,only:gaussian_process_regressor,gaussian_process_classifier
 implicit none
 private
 public::reset_gp_fit,clone_gp_parameters
 interface clone_gp_parameters
  module procedure clone_gpr_parameters,clone_gpc_parameters
 end interface
contains
 function clone_gpr_parameters(source)result(model)
  type(gaussian_process_regressor),intent(in)::source
  type(gaussian_process_regressor)::model
  model%alpha=source%alpha;model%length_scale=source%length_scale
  model%amplitude=source%amplitude;model%noise_level=source%noise_level
  if(allocated(source%alpha_values))model%alpha_values=source%alpha_values
  model%normalize_y=source%normalize_y;model%kernel=source%kernel
  model%optimizer=source%optimizer;model%optimizer_function=>source%optimizer_function
  model%n_restarts_optimizer=source%n_restarts_optimizer;model%random_state=source%random_state
  model%max_iter=source%max_iter;model%max_fun=source%max_fun;model%n_targets=source%n_targets
  model%tol=source%tol;model%ftol=source%ftol
 end function
 function clone_gpc_parameters(source)result(model)
  type(gaussian_process_classifier),intent(in)::source
  type(gaussian_process_classifier)::model
  model%amplitude=source%amplitude;model%length_scale=source%length_scale;model%kernel=source%kernel
  model%optimizer=source%optimizer;model%optimizer_function=>source%optimizer_function
  model%multi_class=source%multi_class;model%warm_start=source%warm_start
  model%n_restarts_optimizer=source%n_restarts_optimizer;model%random_state=source%random_state
  model%max_iter=source%max_iter;model%max_fun=source%max_fun;model%max_iter_predict=source%max_iter_predict
  model%tol=source%tol;model%ftol=source%ftol
 end function
 subroutine reset_gp_fit(model)
  class(*),intent(inout)::model
  select type(model)
  type is(gaussian_process_regressor);model=clone_gp_parameters(model)
  type is(gaussian_process_classifier);model=clone_gp_parameters(model)
  end select
 end subroutine
end module
