! Constructor-only clones for regression SVM meta-estimators; original MIT adapters.
! Estimator contracts follow sklearn 1.6.1 base.clone and svm/_classes.py (BSD-3-Clause).
module sklearn_svm_clone
 use sklearn_svm,only:svr,nu_svr,linear_svr
 implicit none
 private
 public::reset_svm_regression_clone
contains
  subroutine reset_svm_regression_clone(model)
    class(*),intent(inout)::model
    type(svr)::epsilon_model
    type(nu_svr)::nu_model
    type(linear_svr)::linear_model
    select type(model)
    type is(svr)
      epsilon_model%kernel=model%kernel
      epsilon_model%gamma_rule=model%gamma_rule
      epsilon_model%gamma=model%gamma
      epsilon_model%coef0=model%coef0
      epsilon_model%tol=model%tol
      epsilon_model%degree=model%degree
      epsilon_model%max_iter=model%max_iter
      epsilon_model%c=model%c
      epsilon_model%kernel_function=>model%kernel_function
      epsilon_model%sparse_kernel_function=>model%sparse_kernel_function
      epsilon_model%epsilon=model%epsilon
      epsilon_model%shrinking=model%shrinking
      model=epsilon_model
    type is(nu_svr)
      nu_model%kernel=model%kernel
      nu_model%gamma_rule=model%gamma_rule
      nu_model%gamma=model%gamma
      nu_model%coef0=model%coef0
      nu_model%tol=model%tol
      nu_model%degree=model%degree
      nu_model%max_iter=model%max_iter
      nu_model%c=model%c
      nu_model%kernel_function=>model%kernel_function
      nu_model%sparse_kernel_function=>model%sparse_kernel_function
      nu_model%nu=model%nu
      nu_model%shrinking=model%shrinking
      model=nu_model
    type is(linear_svr)
      linear_model%c=model%c
      linear_model%tol=model%tol
      linear_model%intercept_scaling=model%intercept_scaling
      linear_model%epsilon=model%epsilon
      linear_model%max_iter=model%max_iter
      linear_model%fit_intercept=model%fit_intercept
      linear_model%loss=model%loss
      linear_model%dual=model%dual
      linear_model%random_state=model%random_state
      model=linear_model
    end select
  end subroutine
end module
