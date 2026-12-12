! Calibration base adapters for sklearn 1.6.1 calibration.py contracts.
! Original typed dispatch is MIT; upstream BSD attribution is retained.
module sklearn_calibration_bases
  use sklearn_gp_classification,only:gaussian_process_classifier
  use sklearn_transformer_protocol,only:dense_transformer
  use sklearn_feature_storage,only:composition_matrix
  use sklearn_discriminant_analysis,only:quadratic_discriminant_analysis
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix
  use sklearn_tree,only:decision_tree_classifier
  use sklearn_ensemble,only:random_forest_classifier
  use sklearn_ridge_classification,only:ridge_classifier
  use sklearn_svm,only:linear_svc
  use sklearn_sgd,only:sgd_classifier
  use sklearn_linear_model,only:perceptron,passive_aggressive_classifier
  use sklearn_neural_network,only:mlp_classifier
  use sklearn_dummy,only:dummy_classifier
  use sklearn_adaboost,only:adaboost_classifier
  use sklearn_base_dispatch,only:base_decision
  use sklearn_recursive_bases,only:recursive_reset,recursive_train,recursive_probabilities,recursive_decisions
  implicit none
  private
  public::calibration_base_supported,calibration_base_train,calibration_base_classes,calibration_base_response
contains
  recursive logical function calibration_base_supported(model)result(ok)
    class(*),intent(in)::model
    ok=.true.
    select type(model)
    type is(gaussian_process_classifier)
    class is(quadratic_discriminant_analysis)
    class is(dense_transformer)
      ok=model%bridge_kind()==1.and.model%bridge_supports('fit_classification').and. &
        (model%bridge_supports('decision_function').or.model%bridge_supports('predict_proba'))
    class is(decision_tree_classifier)
    class is(random_forest_classifier)
    class is(ridge_classifier)
    type is(linear_svc)
    type is(sgd_classifier)
    type is(perceptron)
    type is(passive_aggressive_classifier)
    type is(mlp_classifier)
    type is(dummy_classifier)
    type is(adaboost_classifier)
    class default;ok=.false.
    end select
  end function
  recursive function calibration_base_classes(model)result(labels)
    class(*),intent(in)::model
    integer,allocatable::labels(:)
    select type(model)
    type is(gaussian_process_classifier)
      call require(allocated(model%pi_),'prefit calibration estimator is not fitted')
      labels=model%classes_
    class is(quadratic_discriminant_analysis)
      call require(allocated(model%classes_),'prefit calibration estimator is not fitted')
      labels=model%classes_
    class is(dense_transformer)
      call require(model%is_fitted(),'prefit calibration estimator is not fitted')
      labels=model%bridge_classes()
    class is(decision_tree_classifier)
      call require(allocated(model%classes_),'prefit calibration estimator is not fitted')
      labels=model%classes_
    class is(random_forest_classifier)
      call require(allocated(model%classes_),'prefit calibration estimator is not fitted')
      labels=model%classes_
    class is(ridge_classifier)
      call require(allocated(model%classes_),'prefit calibration estimator is not fitted')
      labels=model%classes_
    type is(linear_svc)
      call require(allocated(model%classes_),'prefit calibration estimator is not fitted')
      labels=model%classes_
    type is(sgd_classifier)
      call require(allocated(model%classes_),'prefit calibration estimator is not fitted')
      labels=model%classes_
    type is(perceptron)
      call require(allocated(model%classes_),'prefit calibration estimator is not fitted')
      labels=model%classes_
    type is(passive_aggressive_classifier)
      call require(allocated(model%classes_),'prefit calibration estimator is not fitted')
      labels=model%classes_
    type is(mlp_classifier)
      call require(allocated(model%classes_),'prefit calibration estimator is not fitted')
      labels=model%classes_
    type is(dummy_classifier)
      call require(allocated(model%classes_),'prefit calibration estimator is not fitted')
      labels=model%classes_
    type is(adaboost_classifier)
      call require(allocated(model%classes_),'prefit calibration estimator is not fitted')
      labels=model%classes_
    class default;call require(.false.,'unsupported calibrated classifier estimator')
    end select
  end function
  recursive subroutine calibration_base_train(model,x,stored,y,sample_weight)
    class(*),intent(inout)::model
    real(dp),optional,intent(in)::x(:,:),sample_weight(:)
    type(csr_matrix),optional,intent(in)::stored
    integer,intent(in)::y(:)
    logical::weighted
    type(composition_matrix)::input
    call require(calibration_base_supported(model),'unsupported calibrated classifier estimator')
    select type(model)
    class is(dense_transformer)
      if(present(stored))then
        input%sparse=stored
      else
        input%dense=x
      endif
      call model%bridge_reset()
      if(model%bridge_supports('fit_sample_weight'))then
        call model%bridge_fit_classification(input,y,sample_weight)
      else
        ! Source Pipeline.fit has no explicit sample_weight parameter.
        call model%bridge_fit_classification(input,y)
      endif
      return
    end select
    call recursive_reset(model)
    ! sklearn 1.6.1 still weights calibration when fit does not accept weights.
    weighted=present(sample_weight)
    select type(model)
    type is(gaussian_process_classifier);weighted=.false.
    class is(quadratic_discriminant_analysis);weighted=.false.
    type is(mlp_classifier);weighted=.false.
    type is(passive_aggressive_classifier);weighted=.false.
    end select
    if(weighted)then
      call recursive_train(model,x=x,stored=stored,yi=y,sample_weight=sample_weight)
    else
      call recursive_train(model,x=x,stored=stored,yi=y)
    endif
  end subroutine
  recursive function calibration_base_response(model,x,stored,calibration_method)result(values)
    class(*),intent(in)::model
    real(dp),optional,intent(in)::x(:,:)
    type(csr_matrix),optional,intent(in)::stored
    character(*),optional,intent(in)::calibration_method
    real(dp),allocatable::values(:,:)
    type(composition_matrix)::input
    select type(model)
    class is(dense_transformer)
      if(present(stored))then
        input%sparse=stored
      else
        input%dense=x
      endif
      if(model%bridge_supports('decision_function'))then
        values=model%bridge_component_decision(input)
      else
        values=model%bridge_component_proba(input)
      endif
      return
    type is(adaboost_classifier)
      if(present(stored).and.present(calibration_method))then
        if(calibration_method=='sigmoid')call require(size(model%classes_)>1, &
          'Source sigmoid sparse single-class AdaBoost response is unsupported')
      endif
    end select
    if(base_decision(model))then
      values=recursive_decisions(model,x,stored)
    else
      values=recursive_probabilities(model,x,stored)
    endif
  end function
end module
