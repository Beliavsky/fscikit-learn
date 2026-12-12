! Parameter-only copies at native sklearn-style clone sites (MIT).
! The historical reset_sgd_fit entry point also resets Huber, histogram and GP fit state.
! Preserve constructor controls and discard learned state, as sklearn.base.clone.
module sklearn_sgd_clone
  use sklearn_gp_clone,only:reset_gp_fit
  use sklearn_hist_gradient_boosting,only:hist_gradient_boosting_regressor,hist_gradient_boosting_classifier
  use sklearn_perceptron,only:perceptron,clone_perceptron_parameters
  use sklearn_sgd, only: sgd_regressor,sgd_classifier
  use sklearn_linear_model,only:passive_aggressive_regressor,passive_aggressive_classifier,logistic_regression
  use sklearn_quantile,only:quantile_regressor
  use sklearn_linear_model,only:elastic_net,ard_regression,bayesian_ridge,huber_regressor,tweedie_regressor,poisson_regressor,gamma_regressor
  implicit none
  private
  public :: clone_sgd_parameters,reset_sgd_fit
  public :: clone_quantile_parameters,clone_pa_parameters
  interface clone_sgd_parameters
    module procedure clone_sgdr_parameters,clone_sgdc_parameters
  end interface
  interface clone_pa_parameters
    module procedure clone_par_parameters,clone_pac_parameters
  end interface
contains
  function clone_par_parameters(source)result(model)
    type(passive_aggressive_regressor),intent(in)::source
    type(passive_aggressive_regressor)::model
    model%c=source%c;model%tol=source%tol;model%epsilon=source%epsilon;model%loss=source%loss
    model%max_iter=source%max_iter;model%n_iter_no_change=source%n_iter_no_change
    model%average=source%average;model%random_state=source%random_state;model%shuffle=source%shuffle
    model%fit_intercept=source%fit_intercept;model%positive=source%positive;model%warm_start=source%warm_start
    model%early_stopping=source%early_stopping;model%validation_fraction=source%validation_fraction
  end function
  function clone_pac_parameters(source)result(model)
    type(passive_aggressive_classifier),intent(in)::source
    type(passive_aggressive_classifier)::model
    model%c=source%c;model%tol=source%tol;model%loss=source%loss
    model%max_iter=source%max_iter;model%n_iter_no_change=source%n_iter_no_change
    model%average=source%average;model%random_state=source%random_state;model%shuffle=source%shuffle
    model%fit_intercept=source%fit_intercept;model%class_weight_balanced=source%class_weight_balanced
    model%warm_start=source%warm_start
    model%early_stopping=source%early_stopping;model%validation_fraction=source%validation_fraction
  end function
  function clone_quantile_parameters(source)result(model)
    type(quantile_regressor),intent(in)::source
    type(quantile_regressor)::model
    model%quantile=source%quantile;model%alpha=source%alpha;model%fit_intercept=source%fit_intercept
    model%tol=source%tol;model%max_iter=source%max_iter
  end function
  function clone_sgdr_parameters(source) result(model)
    type(sgd_regressor), intent(in) :: source
    type(sgd_regressor) :: model
    model%loss=source%loss;model%penalty=source%penalty;model%learning_rate=source%learning_rate
    model%alpha=source%alpha;model%eta0=source%eta0;model%power_t=source%power_t
    model%epsilon=source%epsilon;model%tol=source%tol;model%l1_ratio=source%l1_ratio
    model%max_iter=source%max_iter;model%n_iter_no_change=source%n_iter_no_change;model%average=source%average
    model%random_state=source%random_state;model%fit_intercept=source%fit_intercept
    model%early_stopping=source%early_stopping;model%validation_fraction=source%validation_fraction
    model%shuffle=source%shuffle;model%warm_start=source%warm_start
  end function
  function clone_sgdc_parameters(source) result(model)
    type(sgd_classifier), intent(in) :: source
    type(sgd_classifier) :: model
    model%loss=source%loss;model%penalty=source%penalty;model%learning_rate=source%learning_rate
    model%alpha=source%alpha;model%eta0=source%eta0;model%power_t=source%power_t
    model%epsilon=source%epsilon;model%tol=source%tol;model%l1_ratio=source%l1_ratio
    model%max_iter=source%max_iter;model%n_iter_no_change=source%n_iter_no_change;model%average=source%average
    model%random_state=source%random_state;model%fit_intercept=source%fit_intercept
    model%early_stopping=source%early_stopping;model%validation_fraction=source%validation_fraction
    model%shuffle=source%shuffle;model%warm_start=source%warm_start;model%class_weight_balanced=source%class_weight_balanced
  end function
  subroutine reset_sgd_fit(model)
    class(*), intent(inout) :: model
    call reset_gp_fit(model)
    select type(model)
    class is(elastic_net)
      if(allocated(model%coef_))deallocate(model%coef_)
      if(allocated(model%coef_matrix_))deallocate(model%coef_matrix_)
      if(allocated(model%intercepts_))deallocate(model%intercepts_)
      if(allocated(model%dual_gaps_))deallocate(model%dual_gaps_)
      if(allocated(model%n_iter_per_target_))deallocate(model%n_iter_per_target_)
      if(allocated(model%converged_per_target_))deallocate(model%converged_per_target_)
      model%intercept_=0;model%matrix_target_=.false.;model%n_features_in_=0;model%n_targets_=0
      model%n_iter_=0;model%dual_gap_=0;model%converged_=.false.
    type is(logistic_regression)
      block
        type(logistic_regression)::copy
        copy%c=model%c;copy%tol=model%tol;copy%max_iter=model%max_iter
        copy%fit_intercept=model%fit_intercept;copy%warm_start=model%warm_start
        copy%solver=model%solver;copy%penalty=model%penalty;copy%multi_class=model%multi_class
        copy%dual=model%dual;copy%intercept_scaling=model%intercept_scaling;copy%random_state=model%random_state
        copy%l1_ratio=model%l1_ratio
        copy%class_weight_mode=model%class_weight_mode;copy%class_weights=model%class_weights
        model=copy
      end block
    type is(hist_gradient_boosting_regressor)
      block
        type(hist_gradient_boosting_regressor) :: copy
        copy%max_iter=model%max_iter;copy%max_leaf_nodes=model%max_leaf_nodes;copy%max_depth=model%max_depth
        copy%min_samples_leaf=model%min_samples_leaf;copy%max_bins=model%max_bins;copy%random_state=model%random_state
        copy%validation_count=model%validation_count;copy%validation_fraction=model%validation_fraction
        copy%n_iter_no_change=model%n_iter_no_change;copy%learning_rate=model%learning_rate
        copy%l2_regularization=model%l2_regularization;copy%tol=model%tol;copy%max_features=model%max_features
        copy%warm_start=model%warm_start;copy%early_stopping=model%early_stopping
        copy%early_stopping_mode=model%early_stopping_mode;copy%scoring=model%scoring
        copy%interaction_cst=model%interaction_cst;copy%loss=model%loss
        if(allocated(model%monotonic_cst)) copy%monotonic_cst=model%monotonic_cst
        if(allocated(model%categorical_features)) copy%categorical_features=model%categorical_features
        if(allocated(model%categorical_indices)) copy%categorical_indices=model%categorical_indices
        if(allocated(model%interaction_groups)) copy%interaction_groups=model%interaction_groups
        copy%quantile=model%quantile
        model=copy
      end block
    type is(hist_gradient_boosting_classifier)
      block
        type(hist_gradient_boosting_classifier) :: copy
        copy%max_iter=model%max_iter;copy%max_leaf_nodes=model%max_leaf_nodes;copy%max_depth=model%max_depth
        copy%min_samples_leaf=model%min_samples_leaf;copy%max_bins=model%max_bins;copy%random_state=model%random_state
        copy%validation_count=model%validation_count;copy%validation_fraction=model%validation_fraction
        copy%n_iter_no_change=model%n_iter_no_change;copy%learning_rate=model%learning_rate
        copy%l2_regularization=model%l2_regularization;copy%tol=model%tol;copy%max_features=model%max_features
        copy%warm_start=model%warm_start;copy%early_stopping=model%early_stopping
        copy%early_stopping_mode=model%early_stopping_mode;copy%scoring=model%scoring
        copy%interaction_cst=model%interaction_cst;copy%loss=model%loss
        if(allocated(model%monotonic_cst)) copy%monotonic_cst=model%monotonic_cst
        if(allocated(model%categorical_features)) copy%categorical_features=model%categorical_features
        if(allocated(model%categorical_indices)) copy%categorical_indices=model%categorical_indices
        if(allocated(model%interaction_groups)) copy%interaction_groups=model%interaction_groups
        copy%class_weight=model%class_weight
        if(allocated(model%class_weights)) copy%class_weights=model%class_weights
        model=copy
      end block
    type is(perceptron)
      model=clone_perceptron_parameters(model)
    type is(passive_aggressive_regressor)
      model=clone_pa_parameters(model)
    type is(passive_aggressive_classifier)
      model=clone_pa_parameters(model)
    type is(quantile_regressor)
      model=clone_quantile_parameters(model)
    type is(ard_regression)
      block
        type(ard_regression)::copy
        copy%fit_intercept=model%fit_intercept;copy%positive=model%positive;copy%compute_score=model%compute_score
        copy%max_iter=model%max_iter;copy%tol=model%tol;copy%alpha_1=model%alpha_1;copy%alpha_2=model%alpha_2
        copy%lambda_1=model%lambda_1;copy%lambda_2=model%lambda_2;copy%threshold_lambda=model%threshold_lambda
        model=copy
      end block
    type is(bayesian_ridge)
      block
        type(bayesian_ridge)::copy
        copy%fit_intercept=model%fit_intercept;copy%positive=model%positive;copy%compute_score=model%compute_score
        copy%max_iter=model%max_iter;copy%tol=model%tol;copy%alpha_1=model%alpha_1;copy%alpha_2=model%alpha_2
        copy%lambda_1=model%lambda_1;copy%lambda_2=model%lambda_2
        copy%alpha_init=model%alpha_init;copy%lambda_init=model%lambda_init;model=copy
      end block
    type is(huber_regressor)
      block
        type(huber_regressor)::copy
        copy%fit_intercept=model%fit_intercept;copy%positive=model%positive
        copy%epsilon=model%epsilon;copy%alpha=model%alpha;copy%tol=model%tol
        copy%max_iter=model%max_iter;copy%warm_start=model%warm_start
        model=copy
      end block
    type is(tweedie_regressor)
      block
        type(tweedie_regressor)::copy
        copy%fit_intercept=model%fit_intercept;copy%positive=model%positive
        copy%solver=model%solver;copy%power=model%power;copy%link=model%link;copy%alpha=model%alpha;copy%tol=model%tol
        copy%max_iter=model%max_iter;copy%warm_start=model%warm_start
        model=copy
      end block
    type is(poisson_regressor)
      block
        type(poisson_regressor)::copy
        copy%fit_intercept=model%fit_intercept;copy%positive=model%positive
        copy%solver=model%solver;copy%power=model%power;copy%link=model%link;copy%alpha=model%alpha;copy%tol=model%tol
        copy%max_iter=model%max_iter;copy%warm_start=model%warm_start
        model=copy
      end block
    type is(gamma_regressor)
      block
        type(gamma_regressor)::copy
        copy%fit_intercept=model%fit_intercept;copy%positive=model%positive
        copy%solver=model%solver;copy%power=model%power;copy%link=model%link;copy%alpha=model%alpha;copy%tol=model%tol
        copy%max_iter=model%max_iter;copy%warm_start=model%warm_start
        model=copy
      end block
    type is(sgd_regressor)
      model=clone_sgd_parameters(model)
    type is(sgd_classifier)
      model=clone_sgd_parameters(model)
    end select
  end subroutine
end module
