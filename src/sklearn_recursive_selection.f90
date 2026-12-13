! Native adaptation of sklearn 1.6.1 feature_selection/_rfe.py (BSD-3-Clause).
module sklearn_recursive_selection
  use sklearn_transformer_protocol,only:dense_transformer
  use sklearn_common
  use sklearn_linear_model, only: linear_regression,logistic_regression,elastic_net,ransac_regressor
  use sklearn_feature_extraction,only:feature_string
  use sklearn_recursive_bases
  use sklearn_recursive_scoring
  use sklearn_matrix_classification,only:classifier_matrix_response,classifier_integer_labels,matrix_classifier_supported,fit_matrix_classifier
  use sklearn_response_storage,only:matrix_prediction
  use sklearn_matrix_regression,only:matrix_regressor_supported,fit_matrix_regressor,predict_matrix_regressor,reset_matrix_regressor_clone
  use sklearn_named_metrics,only:known_scorer
  use sklearn_metrics,only:r2_score,accuracy_score
  use sklearn_model_selection, only: kfold,index_split
  use sklearn_fold_splitters,only:stratified_kfold
  use sklearn_sparse,only:csr_matrix
  use sklearn_csc,only:csc_matrix,csr_from_csc,csc_from_csr,csr_active_prefix
  use sklearn_sparse_indexing,only:csr_columns
  use sklearn_libsvm_sparse,only:sparse_rows
  use sklearn_sparse_leaf_dispatch,only:sparse_leaf_supported
  use sklearn_numpy_ordering,only:numpy_argsort
  use sklearn_ieee_math,only:ieee_product,ieee_total,ieee_quotient,ieee_difference,ieee_argmax
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  implicit none
  private
  public :: rfe,rfecv,rfecv_results,reset_recursive_fit
  type :: rfecv_results
    integer, allocatable :: n_features(:)
    real(dp), allocatable :: mean_test_score(:),std_test_score(:),split_test_score(:,:)
  end type
  type :: rfe
    integer :: n_features_to_select=0,n_features_=0,n_features_in_=0,n_outputs_=0
    logical::matrix_target_=.false.
    logical,private::fit_override_=.false.
    real(dp) :: step=1,feature_fraction=.5_dp
    logical::use_fraction=.false.
    type(feature_string),allocatable::feature_names_in_(:)
    logical, allocatable :: support_(:)
    integer, allocatable :: ranking_(:)
    class(*),allocatable::estimator,estimator_
    logical::is_classifier_=.false.
    character(512)::importance_getter='auto'
    procedure(recursive_importance_callback),pointer,nopass::importance_function=>null()
    class(linear_regression), allocatable :: regression_estimator_
    type(logistic_regression), allocatable :: classifier_estimator_
  contains
    procedure :: fit_regression=>rfe_reg_fit
    procedure :: fit_classification=>rfe_class_fit
    procedure::fit_csr_regression=>rfe_csr_reg_fit,fit_csr_classification=>rfe_csr_class_fit
    procedure::fit_csc_regression=>rfe_csc_reg_fit,fit_csc_classification=>rfe_csc_class_fit
    procedure::fit_matrix_dense=>rfe_matrix_fit,fit_matrix_csr=>rfe_matrix_fit_csr,fit_matrix_csc=>rfe_matrix_fit_csc
    procedure::fit_integer_matrix_dense=>rfe_im_fit,fit_integer_matrix_csr=>rfe_im_fit_csr,fit_integer_matrix_csc=>rfe_im_fit_csc
    generic :: fit=>fit_regression,fit_classification,fit_csr_regression,fit_csr_classification,fit_csc_regression,fit_csc_classification, &
      fit_matrix_dense,fit_matrix_csr,fit_matrix_csc,fit_integer_matrix_dense,fit_integer_matrix_csr,fit_integer_matrix_csc
    procedure :: fit_transform_regression=>rfe_reg_fit_transform
    procedure :: fit_transform_classification=>rfe_class_fit_transform
    procedure::ft_csr_regression=>rfe_csr_reg_ft,ft_csr_classification=>rfe_csr_class_ft
    procedure::ft_csc_regression=>rfe_csc_reg_ft,ft_csc_classification=>rfe_csc_class_ft
    procedure::ft_matrix_dense=>rfe_matrix_ft,ft_matrix_csr=>rfe_matrix_ft_csr,ft_matrix_csc=>rfe_matrix_ft_csc
    procedure::ft_integer_matrix_dense=>rfe_im_ft,ft_integer_matrix_csr=>rfe_im_ft_csr,ft_integer_matrix_csc=>rfe_im_ft_csc
    generic :: fit_transform=>fit_transform_regression,fit_transform_classification,ft_csr_regression,ft_csr_classification,ft_csc_regression,ft_csc_classification, &
      ft_matrix_dense,ft_matrix_csr,ft_matrix_csc,ft_integer_matrix_dense,ft_integer_matrix_csr,ft_integer_matrix_csc
    procedure::transform_dense=>rfe_transform,transform_csr=>rfe_transform_csr,transform_csc=>rfe_transform_csc
    generic::transform=>transform_dense,transform_csr,transform_csc
    procedure::inverse_transform_dense=>rfe_inverse,inverse_transform_csr=>rfe_inverse_csr,inverse_transform_csc=>rfe_inverse_csc
    generic::inverse_transform=>inverse_transform_dense,inverse_transform_csr,inverse_transform_csc
    procedure :: get_support=>rfe_support
    procedure::get_support_indices=>rfe_indices
    procedure::get_feature_names_out=>rfe_feature_names
    procedure,private::select_count,select_fraction
    generic::set_n_features_to_select=>select_count,select_fraction
    procedure::predict_dense=>rfe_predict,predict_csr=>rfe_predict_csr,predict_csc=>rfe_predict_csc
    generic::predict=>predict_dense,predict_csr,predict_csc
    procedure::predict_matrix_dense=>rfe_matrix_predict,predict_matrix_csr=>rfe_matrix_predict_csr,predict_matrix_csc=>rfe_matrix_predict_csc
    generic::predict_matrix=>predict_matrix_dense,predict_matrix_csr,predict_matrix_csc
    procedure::classes_matrix_dense=>rfe_im_predict,classes_matrix_csr=>rfe_im_predict_csr,classes_matrix_csc=>rfe_im_predict_csc
    generic::predict_classes_matrix=>classes_matrix_dense,classes_matrix_csr,classes_matrix_csc
    procedure::response_dense=>rfe_response,response_csr=>rfe_response_csr,response_csc=>rfe_response_csc
    generic::predict_response=>response_dense,response_csr,response_csc
    procedure::predict_classes_dense=>rfe_predict_classes,predict_classes_csr=>rfe_predict_classes_csr,predict_classes_csc=>rfe_predict_classes_csc
    generic::predict_classes=>predict_classes_dense,predict_classes_csr,predict_classes_csc
    procedure::predict_proba_dense=>rfe_proba,predict_proba_csr=>rfe_proba_csr,predict_proba_csc=>rfe_proba_csc
    generic::predict_proba=>predict_proba_dense,predict_proba_csr,predict_proba_csc
    procedure::log_proba_dense=>rfe_log_proba,log_proba_csr=>rfe_log_proba_csr,log_proba_csc=>rfe_log_proba_csc
    generic::predict_log_proba=>log_proba_dense,log_proba_csr,log_proba_csc
    procedure::decision_function_dense=>rfe_decision,decision_function_csr=>rfe_decision_csr,decision_function_csc=>rfe_decision_csc
    generic::decision_function=>decision_function_dense,decision_function_csr,decision_function_csc
    procedure :: score_regression=>rfe_reg_score
    procedure :: score_classification=>rfe_class_score
    procedure::score_csr_regression=>rfe_csr_reg_score,score_csr_classification=>rfe_csr_class_score
    procedure::score_csc_regression=>rfe_csc_reg_score,score_csc_classification=>rfe_csc_class_score
    procedure::score_matrix_dense=>rfe_matrix_score,score_matrix_csr=>rfe_matrix_score_csr,score_matrix_csc=>rfe_matrix_score_csc
    procedure::score_im_dense=>rfe_im_score,score_im_csr=>rfe_im_score_csr,score_im_csc=>rfe_im_score_csc
    generic :: score=>score_regression,score_classification,score_csr_regression,score_csr_classification, &
      score_csc_regression,score_csc_classification,score_matrix_dense,score_matrix_csr,score_matrix_csc,score_im_dense,score_im_csr,score_im_csc
  end type
  type, extends(rfe) :: rfecv
    integer :: min_features_to_select=1,cv=5
    character(64)::scoring='auto'
    type(index_split),allocatable::cv_splits(:)
    procedure(recursive_cv_scorer),pointer,nopass::score_function=>null()
    procedure(recursive_matrix_cv_scorer),pointer,nopass::matrix_score_function=>null()
    type(rfecv_results) :: cv_results_
  contains
    procedure :: fit_regression=>rfecv_reg_fit
    procedure :: fit_classification=>rfecv_class_fit
    procedure::fit_csr_regression=>rfecv_csr_reg_fit,fit_csr_classification=>rfecv_csr_class_fit
    procedure::fit_csc_regression=>rfecv_csc_reg_fit,fit_csc_classification=>rfecv_csc_class_fit
  end type
contains
  recursive subroutine rfe_matrix_fit(self,x,y,estimator,feature_names,sample_weight,cv_sample_weight)
    class(rfe),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:,:)
    class(*),optional,intent(in)::estimator
    character(*),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    class(*),allocatable::configured
    logical::classifier
    integer,allocatable::labels(:,:)
    call configured_estimator(self,estimator,configured)
    classifier=recursive_supported(configured,.true.).or.matrix_classifier_supported(configured)
    call require(classifier.or.matrix_regressor_supported(configured),'unsupported RFE matrix estimator')
    if(classifier)labels=classifier_integer_labels(y)
    call validate_names(size(x,2),feature_names)
    call check_x(y);call require(size(x,1)==size(y,1),'X and y sample counts differ')
    select type(self)
    class is(rfecv)
      if(.not.allocated(self%cv_splits))call require(self%cv>=2.and.self%cv<=size(y,1),'invalid KFold n_splits')
      if(classifier)then
        call run_cv(self,x=x,ym=y,clf=configured,sample_weight=sample_weight,cv_sample_weight=cv_sample_weight)
      else
      call run_cv(self,x=x,ym=y,reg=configured,sample_weight=sample_weight,cv_sample_weight=cv_sample_weight)
      endif
    class default
      call require(.not.present(cv_sample_weight),'RFE has no CV scoring weights')
      if(classifier)then
        call run_elimination(self,x=x,target=selection_target(self,size(x,2)),ym=y,clf=configured,sample_weight=sample_weight)
      else
      call run_elimination(self,x=x,target=selection_target(self,size(x,2)),ym=y,reg=configured,sample_weight=sample_weight)
      endif
    end select
    call record_names(self,feature_names)
  end subroutine
  recursive function rfe_matrix_ft(self,x,y,estimator,feature_names,sample_weight,cv_sample_weight)result(z)
    class(rfe),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:,:)
    class(*),optional,intent(in)::estimator
    character(*),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    real(dp),allocatable::z(:,:)
    call self%fit(x,y,estimator,feature_names,sample_weight,cv_sample_weight)
    z=self%transform(x)
  end function
  recursive function rfe_matrix_predict(self,x)result(y)
    class(rfe),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::y(:,:)
    type(matrix_prediction)::response
    call require(allocated(self%estimator_),'RFE is not fitted')
    if(self%is_classifier_)then
      response=classifier_matrix_response(self%estimator_,self%transform(x),'predict');y=response%values
    else
    y=predict_matrix_regressor(self%estimator_,self%transform(x))
    endif
  end function
  recursive real(dp)function rfe_matrix_score(self,x,y,sample_weight)result(value)
    class(rfe),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    procedure(recursive_matrix_cv_scorer),pointer::callback
    character(64)::scoring
    nullify(callback);scoring='auto'
    call require(allocated(self%estimator_),'RFE is not fitted')
    call validate_recursive_matrix_score_weights(self%estimator_,sample_weight)
    call require(size(x,1)==size(y,1),'X and y sample counts differ')
    select type(self)
    class is(rfecv)
      scoring=self%scoring
      if(associated(self%matrix_score_function))then
        value=self%matrix_score_function(self,y,x=x,sample_weight=sample_weight);return
      endif
    class default
      select type(model=>self%estimator_)
      class is(dense_transformer)
        value=model%bridge_score_matrix(self%transform(x),y,sample_weight);return
      end select
    end select
    value=recursive_matrix_cv_score(self%estimator_,scoring,callback,y,x=self%transform(x),sample_weight=sample_weight)
  end function
  recursive subroutine rfe_matrix_fit_csr(self,x,y,estimator,feature_names,sample_weight,cv_sample_weight)
    class(rfe),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    class(*),optional,intent(in)::estimator
    character(*),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    class(*),allocatable::configured
    logical::classifier
    integer,allocatable::labels(:,:)
    call configured_estimator(self,estimator,configured)
    classifier=recursive_supported(configured,.true.).or.matrix_classifier_supported(configured)
    call require(classifier.or.matrix_regressor_supported(configured),'unsupported RFE matrix estimator')
    if(classifier)labels=classifier_integer_labels(y)
    call validate_names(x%n_cols,feature_names)
    call check_x(y);call require(x%n_rows==size(y,1),'X and y sample counts differ')
    select type(self)
    class is(rfecv)
      if(.not.allocated(self%cv_splits))call require(self%cv>=2.and.self%cv<=size(y,1),'invalid KFold n_splits')
      if(classifier)then
        call run_cv(self,stored=x,ym=y,clf=configured,sample_weight=sample_weight,cv_sample_weight=cv_sample_weight)
      else
      call run_cv(self,stored=x,ym=y,reg=configured,sample_weight=sample_weight,cv_sample_weight=cv_sample_weight)
      endif
    class default
      call require(.not.present(cv_sample_weight),'RFE has no CV scoring weights')
      if(classifier)then
        call run_elimination(self,stored=x,target=selection_target(self,x%n_cols),ym=y,clf=configured,sample_weight=sample_weight)
      else
      call run_elimination(self,stored=x,target=selection_target(self,x%n_cols),ym=y,reg=configured,sample_weight=sample_weight)
      endif
    end select
    call record_names(self,feature_names)
  end subroutine
  recursive function rfe_matrix_ft_csr(self,x,y,estimator,feature_names,sample_weight,cv_sample_weight)result(z)
    class(rfe),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    class(*),optional,intent(in)::estimator
    character(*),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    type(csr_matrix)::z
    call self%fit(x,y,estimator,feature_names,sample_weight,cv_sample_weight)
    z=self%transform(x)
  end function
  recursive function rfe_matrix_predict_csr(self,x)result(y)
    class(rfe),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::y(:,:)
    type(matrix_prediction)::response
    call require(allocated(self%estimator_),'RFE is not fitted')
    if(self%is_classifier_)then
      response=classifier_matrix_response(self%estimator_,self%transform(x),'predict');y=response%values
    else
    y=predict_matrix_regressor(self%estimator_,self%transform(x))
    endif
  end function
  recursive real(dp)function rfe_matrix_score_csr(self,x,y,sample_weight)result(value)
    class(rfe),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    procedure(recursive_matrix_cv_scorer),pointer::callback
    character(64)::scoring
    nullify(callback);scoring='auto'
    call require(allocated(self%estimator_),'RFE is not fitted')
    call validate_recursive_matrix_score_weights(self%estimator_,sample_weight)
    call require(x%n_rows==size(y,1),'X and y sample counts differ')
    select type(self)
    class is(rfecv)
      scoring=self%scoring
      if(associated(self%matrix_score_function))then
        value=self%matrix_score_function(self,y,stored=x,sample_weight=sample_weight);return
      endif
    end select
    value=recursive_matrix_cv_score(self%estimator_,scoring,callback,y,stored=self%transform(x),sample_weight=sample_weight)
  end function
  recursive subroutine rfe_matrix_fit_csc(self,x,y,estimator,feature_names,sample_weight,cv_sample_weight)
    class(rfe),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    class(*),optional,intent(in)::estimator
    character(*),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    call self%fit(csr_from_csc(x),y,estimator,feature_names,sample_weight,cv_sample_weight)
  end subroutine
  recursive function rfe_matrix_ft_csc(self,x,y,estimator,feature_names,sample_weight,cv_sample_weight)result(z)
    class(rfe),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    class(*),optional,intent(in)::estimator
    character(*),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    type(csr_matrix)::z
    call self%fit(x,y,estimator,feature_names,sample_weight,cv_sample_weight)
    z=self%transform(x)
  end function
  recursive function rfe_matrix_predict_csc(self,x)result(y)
    class(rfe),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp),allocatable::y(:,:)
    type(matrix_prediction)::response
    call require(allocated(self%estimator_),'RFE is not fitted')
    y=self%predict_matrix(csr_from_csc(x))
  end function
  recursive real(dp)function rfe_matrix_score_csc(self,x,y,sample_weight)result(value)
    class(rfe),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    value=self%score(csr_from_csc(x),y,sample_weight)
  end function
  recursive subroutine rfe_im_fit(self,x,y,estimator,feature_names,sample_weight,cv_sample_weight)
    class(rfe),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:,:)
    class(*),optional,intent(in)::estimator
    character(*),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    call self%fit(x,real(y,dp),estimator,feature_names,sample_weight,cv_sample_weight)
  end subroutine
  recursive function rfe_im_ft(self,x,y,estimator,feature_names,sample_weight,cv_sample_weight)result(z)
    class(rfe),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:,:)
    class(*),optional,intent(in)::estimator
    character(*),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    real(dp),allocatable::z(:,:)
    z=self%fit_transform(x,real(y,dp),estimator,feature_names,sample_weight,cv_sample_weight)
  end function
  recursive function rfe_im_predict(self,x)result(y)
    class(rfe),intent(in)::self
    real(dp),intent(in)::x(:,:)
    integer,allocatable::y(:,:)
    call require(self%is_classifier_,'RFE has no fitted classifier')
    y=nint(self%predict_matrix(x))
  end function
  recursive real(dp)function rfe_im_score(self,x,y,sample_weight)result(value)
    class(rfe),intent(in)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    value=self%score(x,real(y,dp),sample_weight)
  end function
  recursive function rfe_response(self,x,method)result(response)
    class(rfe),intent(in)::self
    real(dp),intent(in)::x(:,:)
    character(*),intent(in)::method
    type(matrix_prediction)::response
    call require(allocated(self%estimator_).and.self%is_classifier_,'RFE has no fitted classifier')
    response=classifier_matrix_response(self%estimator_,self%transform(x),method)
  end function
  recursive subroutine rfe_im_fit_csr(self,x,y,estimator,feature_names,sample_weight,cv_sample_weight)
    class(rfe),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    class(*),optional,intent(in)::estimator
    character(*),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    call self%fit(x,real(y,dp),estimator,feature_names,sample_weight,cv_sample_weight)
  end subroutine
  recursive function rfe_im_ft_csr(self,x,y,estimator,feature_names,sample_weight,cv_sample_weight)result(z)
    class(rfe),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    class(*),optional,intent(in)::estimator
    character(*),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    type(csr_matrix)::z
    z=self%fit_transform(x,real(y,dp),estimator,feature_names,sample_weight,cv_sample_weight)
  end function
  recursive function rfe_im_predict_csr(self,x)result(y)
    class(rfe),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer,allocatable::y(:,:)
    call require(self%is_classifier_,'RFE has no fitted classifier')
    y=nint(self%predict_matrix(x))
  end function
  recursive real(dp)function rfe_im_score_csr(self,x,y,sample_weight)result(value)
    class(rfe),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    value=self%score(x,real(y,dp),sample_weight)
  end function
  recursive function rfe_response_csr(self,x,method)result(response)
    class(rfe),intent(in)::self
    type(csr_matrix),intent(in)::x
    character(*),intent(in)::method
    type(matrix_prediction)::response
    call require(allocated(self%estimator_).and.self%is_classifier_,'RFE has no fitted classifier')
    response=classifier_matrix_response(self%estimator_,self%transform(x),method)
  end function
  recursive subroutine rfe_im_fit_csc(self,x,y,estimator,feature_names,sample_weight,cv_sample_weight)
    class(rfe),intent(inout)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    class(*),optional,intent(in)::estimator
    character(*),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    call self%fit(x,real(y,dp),estimator,feature_names,sample_weight,cv_sample_weight)
  end subroutine
  recursive function rfe_im_ft_csc(self,x,y,estimator,feature_names,sample_weight,cv_sample_weight)result(z)
    class(rfe),intent(inout)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    class(*),optional,intent(in)::estimator
    character(*),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    type(csr_matrix)::z
    z=self%fit_transform(x,real(y,dp),estimator,feature_names,sample_weight,cv_sample_weight)
  end function
  recursive function rfe_im_predict_csc(self,x)result(y)
    class(rfe),intent(in)::self
    type(csc_matrix),intent(in)::x
    integer,allocatable::y(:,:)
    call require(self%is_classifier_,'RFE has no fitted classifier')
    y=nint(self%predict_matrix(x))
  end function
  recursive real(dp)function rfe_im_score_csc(self,x,y,sample_weight)result(value)
    class(rfe),intent(in)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    value=self%score(x,real(y,dp),sample_weight)
  end function
  recursive function rfe_response_csc(self,x,method)result(response)
    class(rfe),intent(in)::self
    type(csc_matrix),intent(in)::x
    character(*),intent(in)::method
    type(matrix_prediction)::response
    call require(allocated(self%estimator_).and.self%is_classifier_,'RFE has no fitted classifier')
    response=classifier_matrix_response(self%estimator_,self%transform(x),method)
  end function
  recursive subroutine validate_weights(n,weights)
    integer,intent(in)::n
    real(dp),optional,intent(in)::weights(:)
    if(.not.present(weights))return
    call require(size(weights)==n,'RFE sample_weight count mismatch')
    call require(all(ieee_is_finite(weights)),'RFE sample_weight contains NaN or infinity')
  end subroutine
  recursive subroutine check_feature_shape(x,n)
    real(dp),intent(in)::x(:,:)
    integer,optional,intent(in)::n
    call require(size(x,1)>0.and.size(x,2)>0,'X must be nonempty')
    if(present(n))call require(size(x,1)==n,'X and y sample counts differ')
  end subroutine
  recursive logical function selector_allows_nan(self)result(ok)
    class(rfe),intent(in)::self
    ok=.false.
    if(allocated(self%estimator).and..not.self%fit_override_)then
      ok=recursive_allows_nan(self%estimator)
    else if(allocated(self%estimator_))then
      ok=recursive_allows_nan(self%estimator_)
    endif
  end function
  recursive subroutine configured_estimator(self,override,model)
    class(rfe),intent(inout)::self
    class(*),optional,intent(in)::override
    class(*),allocatable,intent(out)::model
    self%fit_override_=present(override)
    if(present(override))then
      allocate(model,source=override)
    else
      call require(allocated(self%estimator),'RFE estimator is unallocated')
      allocate(model,source=self%estimator)
    endif
  end subroutine
  recursive subroutine reset_recursive_fit(model)
    class(*),intent(inout)::model
    select type(model)
    class is(rfe)
      if(allocated(model%estimator_))deallocate(model%estimator_)
      if(allocated(model%regression_estimator_))deallocate(model%regression_estimator_)
      if(allocated(model%classifier_estimator_))deallocate(model%classifier_estimator_)
      if(allocated(model%support_))deallocate(model%support_)
      if(allocated(model%ranking_))deallocate(model%ranking_)
      if(allocated(model%feature_names_in_))deallocate(model%feature_names_in_)
      model%fit_override_=.false.
      model%n_features_=0;model%n_features_in_=0;model%n_outputs_=0;model%is_classifier_=.false.;model%matrix_target_=.false.
      select type(model)
      class is(rfecv)
        model%cv_results_=rfecv_results()
      end select
    end select
  end subroutine
  recursive subroutine select_count(self,value)
    class(rfe),intent(inout)::self
    integer,intent(in)::value
    call require(value>=0,'RFE feature count must be nonnegative')
    self%n_features_to_select=value;self%use_fraction=.false.
  end subroutine
  recursive subroutine select_fraction(self,value)
    class(rfe),intent(inout)::self
    real(dp),intent(in)::value
    call require(ieee_is_finite(value),'RFE feature fraction must be finite')
    call require(value>0.and.value<=1,'RFE feature fraction must lie in (0,1]')
    self%feature_fraction=value;self%use_fraction=.true.
  end subroutine
  recursive subroutine validate_names(p,names)
    integer,intent(in)::p
    character(*),optional,intent(in)::names(:)
    if(present(names))call require(size(names)==p,'RFE feature name count mismatch')
  end subroutine
  recursive subroutine record_names(self,names)
    class(rfe),intent(inout)::self
    character(*),optional,intent(in)::names(:)
    integer::i
    if(allocated(self%feature_names_in_))deallocate(self%feature_names_in_)
    if(.not.present(names))return
    allocate(self%feature_names_in_(size(names)))
    do i=1,size(names);self%feature_names_in_(i)%text=trim(names(i));enddo
  end subroutine
  recursive function rfe_feature_names(self,input_features)result(names)
    class(rfe),intent(in)::self
    character(*),optional,intent(in)::input_features(:)
    type(feature_string),allocatable::names(:)
    integer,allocatable::ids(:)
    integer::i
    character(32)::buffer
    ids=self%get_support_indices();allocate(names(size(ids)))
    call validate_names(self%n_features_in_,input_features)
    if(present(input_features).and.allocated(self%feature_names_in_))then
      do i=1,self%n_features_in_
        call require(trim(input_features(i))==self%feature_names_in_(i)%text,'RFE input feature names differ from fitted names')
      enddo
    endif
    do i=1,size(ids)
      if(present(input_features))then
        names(i)%text=trim(input_features(ids(i)))
      else if(allocated(self%feature_names_in_))then
        names(i)%text=self%feature_names_in_(ids(i))%text
      else
        write(buffer,'(a,i0)')'x',ids(i)-1;names(i)%text=trim(buffer)
      endif
    enddo
  end function
  recursive integer function elimination_step(self,p) result(width)
    class(rfe), intent(in) :: self
    integer, intent(in) :: p
    call require(ieee_is_finite(self%step),'nonfinite RFE step')
    call require(self%step>0,'RFE step must be positive')
    if(self%step<1) then
      width=max(1,int(self%step*p))
    else
      width=int(min(self%step,real(p,dp)))
    end if
  end function
  recursive integer function selection_target(self,p) result(target)
    class(rfe), intent(in) :: self
    integer, intent(in) :: p
    if(self%use_fraction)then
      call require(ieee_is_finite(self%feature_fraction),'RFE feature fraction must be finite')
      call require(self%feature_fraction>0.and.self%feature_fraction<=1,'RFE feature fraction must lie in (0,1]')
      target=int(p*self%feature_fraction);return
    endif
    call require(self%n_features_to_select>=0,'RFE feature count must be nonnegative')
    target=self%n_features_to_select
    if(target==0) target=p/2
    target=min(target,p)
  end function
  recursive subroutine rfe_reg_fit(self,x,y,estimator,feature_names,sample_weight,cv_sample_weight)
    class(rfe), intent(inout) :: self
    real(dp), intent(in) :: x(:,:),y(:)
    class(*),optional, intent(in) :: estimator
    character(*),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    class(*),allocatable::configured
    call require(.not.present(cv_sample_weight),'RFE has no CV scoring weights')
    call configured_estimator(self,estimator,configured)
    call validate_names(size(x,2),feature_names)
    if(recursive_supported(configured,.true.))then
      call self%fit(x,recursive_class_targets(y),configured,feature_names,sample_weight,cv_sample_weight);self%fit_override_=present(estimator);return
    endif
    call run_elimination(self,x,selection_target(self,size(x,2)),yr=y,reg=configured,sample_weight=sample_weight)
    call record_names(self,feature_names)
  end subroutine
  recursive subroutine rfe_class_fit(self,x,y,estimator,feature_names,sample_weight,cv_sample_weight)
    class(rfe), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    class(*),optional, intent(in) :: estimator
    character(*),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    class(*),allocatable::configured
    call require(.not.present(cv_sample_weight),'RFE has no CV scoring weights')
    call configured_estimator(self,estimator,configured)
    call validate_names(size(x,2),feature_names)
    if(recursive_supported(configured,.false.))then
      call self%fit(x,real(y,dp),configured,feature_names,sample_weight,cv_sample_weight);self%fit_override_=present(estimator);return
    endif
    call run_elimination(self,x,selection_target(self,size(x,2)),yc=y,clf=configured,sample_weight=sample_weight)
    call record_names(self,feature_names)
  end subroutine
  recursive subroutine run_elimination(self,x,target,yr,yc,reg,clf,test_x,test_yr,test_yc,path,counts,stored,test_stored,sample_weight,test_weight,scoring,score_function,ym,test_ym,matrix_score_function)
    class(rfe), intent(inout) :: self
    real(dp),optional, intent(in) :: x(:,:)
    integer, intent(in) :: target
    real(dp), intent(in), optional :: yr(:),test_x(:,:),test_yr(:)
    integer, intent(in), optional :: yc(:),test_yc(:)
    class(*), intent(in), optional :: reg
    class(*), intent(in), optional :: clf
    real(dp), allocatable, intent(out), optional :: path(:)
    integer, allocatable, intent(out), optional :: counts(:)
    real(dp), allocatable :: importance(:)
    integer, allocatable :: ids(:),features(:),order(:)
    integer :: p,width,nstage,stage,drop,j,n,k
    type(csr_matrix),optional,intent(in)::stored,test_stored
    type(csr_matrix)::design,query
    character(*),optional,intent(in)::scoring
    procedure(recursive_cv_scorer),pointer,optional,intent(in)::score_function
    real(dp),optional,intent(in)::sample_weight(:),test_weight(:)
    real(dp),optional,intent(in)::ym(:,:),test_ym(:,:)
    procedure(recursive_matrix_cv_scorer),pointer,optional,intent(in)::matrix_score_function
    if(present(stored))then
      call stored%validate();p=stored%n_cols;n=stored%n_rows
      call require(n>0.and.p>0,'X must be nonempty')
      if(present(reg).and..not.present(ym))call require(recursive_supported(reg,.false.,.true.),'RFE estimator has no native sparse fit')
      if(present(clf).and..not.present(ym))call require(recursive_supported(clf,.true.,.true.),'RFE estimator has no native sparse fit')
    else
      call check_feature_shape(x);p=size(x,2);n=size(x,1)
    endif
    call validate_weights(n,sample_weight)
    call require(p>=2,'RFE requires at least two input features')
    width=elimination_step(self,p)
    if(present(ym))then
      call require(n==size(ym,1),'X and y sample counts differ');call check_x(ym)
    else if(present(yr)) then
      call require(n==size(yr),'X and y sample counts differ');call check_x(reshape(yr,[size(yr),1]))
    else
      call require(n==size(yc),'X and y sample counts differ')
    end if
    if(present(reg))then
      if(present(ym))then
        call require(matrix_regressor_supported(reg),'unsupported RFE matrix regression estimator')
      else
        call require(recursive_supported(reg,.false.),'unsupported RFE regression estimator')
      endif
    endif
    if(present(clf))call require(recursive_supported(clf,.true.).or.matrix_classifier_supported(clf),'unsupported RFE classification estimator')
    self%is_classifier_=present(clf)
    self%matrix_target_=present(ym);self%n_outputs_=1
    if(present(ym))self%n_outputs_=size(ym,2)
    if(allocated(self%estimator_))deallocate(self%estimator_)
    if(allocated(self%regression_estimator_)) deallocate(self%regression_estimator_)
    if(allocated(self%classifier_estimator_)) deallocate(self%classifier_estimator_)
    self%n_features_in_=p; self%support_=[( .true.,j=1,p)]; self%ranking_=[(1,j=1,p)]
    ids=[(j,j=1,p)]; nstage=(p-target+width-1)/width+1
    if(present(path)) allocate(path(nstage))
    if(present(counts)) allocate(counts(nstage))
    do stage=1,nstage
      features=pack(ids,self%support_)
      if(allocated(self%estimator_))deallocate(self%estimator_)
      if(present(reg))then
        allocate(self%estimator_,source=reg)
      else
        allocate(self%estimator_,source=clf)
      endif
      call recursive_reset(self%estimator_)
      if(present(ym))call reset_matrix_regressor_clone(self%estimator_)
      if(present(stored))then
        design=csr_columns(stored,features)
        if(present(ym))then
          if(present(clf))then
            call fit_matrix_classifier(self%estimator_,design,ym,sample_weight)
          else
            call fit_matrix_regressor(self%estimator_,design,ym,sample_weight)
          endif
        else
          call recursive_train(self%estimator_,stored=design,yr=yr,yi=yc,sample_weight=sample_weight)
        endif
        if(present(path))then
          query=csr_columns(test_stored,features)
          if(present(ym))then
            path(stage)=recursive_matrix_cv_score(self%estimator_,scoring,matrix_score_function,test_ym,stored=query,sample_weight=test_weight)
          else if(present(reg))then
            path(stage)=recursive_cv_score(self%estimator_,scoring,score_function,stored=query,yr=test_yr,sample_weight=test_weight)
          else
            path(stage)=recursive_cv_score(self%estimator_,scoring,score_function,stored=query,yi=test_yc,sample_weight=test_weight)
          endif
        endif
      else
        if(present(ym))then
          if(present(clf))then
            call fit_matrix_classifier(self%estimator_,x(:,features),ym,sample_weight)
          else
            call fit_matrix_regressor(self%estimator_,x(:,features),ym,sample_weight)
          endif
        else
          call recursive_train(self%estimator_,x=x(:,features),yr=yr,yi=yc,sample_weight=sample_weight)
        endif
        if(present(path))then
          if(present(ym))then
            path(stage)=recursive_matrix_cv_score(self%estimator_,scoring,matrix_score_function,test_ym,x=test_x(:,features),sample_weight=test_weight)
          else if(present(reg))then
            path(stage)=recursive_cv_score(self%estimator_,scoring,score_function,x=test_x(:,features),yr=test_yr,sample_weight=test_weight)
          else
            path(stage)=recursive_cv_score(self%estimator_,scoring,score_function,x=test_x(:,features),yi=test_yc,sample_weight=test_weight)
          endif
        endif
      endif
      if(present(counts)) counts(stage)=size(features)
      if(size(features)<=target) exit
      ! Source only requests importance for an actual elimination stage.
      importance=recursive_importances(self%estimator_,self%importance_getter,self%importance_function)
      call require(size(importance)==size(features),'RFE importance feature count mismatch')
      order=numpy_argsort(importance);drop=min(width,size(features)-target)
      self%support_(features(order(:drop)))=.false.
      where(.not.self%support_) self%ranking_=self%ranking_+1
    end do
    self%n_features_=count(self%support_)
    ! Preserve legacy typed fitted views for existing callers.
    select type(model=>self%estimator_)
    class is(linear_regression)
      allocate(self%regression_estimator_,source=model)
    type is(logistic_regression)
      allocate(self%classifier_estimator_,source=model)
    end select
  end subroutine
  recursive subroutine rfecv_reg_fit(self,x,y,estimator,feature_names,sample_weight,cv_sample_weight)
    class(rfecv), intent(inout) :: self
    real(dp), intent(in) :: x(:,:),y(:)
    class(*),optional, intent(in) :: estimator
    character(*),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    class(*),allocatable::configured
    call configured_estimator(self,estimator,configured)
    call validate_names(size(x,2),feature_names)
    if(recursive_supported(configured,.true.))then
      call self%fit(x,recursive_class_targets(y),configured,feature_names,sample_weight,cv_sample_weight);self%fit_override_=present(estimator);return
    endif
    call check_feature_shape(x,size(y)); call check_x(reshape(y,[size(y),1]))
    if(.not.allocated(self%cv_splits))call require(self%cv>=2.and.self%cv<=size(y),'invalid KFold n_splits')
    call run_cv(self,x,yr=y,reg=configured,sample_weight=sample_weight,cv_sample_weight=cv_sample_weight)
    call record_names(self,feature_names)
  end subroutine
  recursive subroutine rfecv_class_fit(self,x,y,estimator,feature_names,sample_weight,cv_sample_weight)
    class(rfecv), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    class(*),optional, intent(in) :: estimator
    character(*),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    class(*),allocatable::configured
    call configured_estimator(self,estimator,configured)
    call validate_names(size(x,2),feature_names)
    if(recursive_supported(configured,.false.))then
      call self%fit(x,real(y,dp),configured,feature_names,sample_weight,cv_sample_weight);self%fit_override_=present(estimator);return
    endif
    call check_feature_shape(x,size(y))
    if(.not.allocated(self%cv_splits))call require(self%cv>=2.and.self%cv<=size(y),'invalid RFECV classification cv')
    call run_cv(self,x,yc=y,clf=configured,sample_weight=sample_weight,cv_sample_weight=cv_sample_weight)
    call record_names(self,feature_names)
  end subroutine
  recursive subroutine run_cv(self,x,yr,yc,reg,clf,stored,sample_weight,cv_sample_weight,ym)
    class(rfecv), intent(inout) :: self
    real(dp),optional, intent(in) :: x(:,:)
    real(dp), intent(in), optional :: yr(:)
    integer, intent(in), optional :: yc(:)
    class(*), intent(in), optional :: reg
    class(*), intent(in), optional :: clf
    type(kfold) :: splitter
    type(index_split), allocatable :: folds(:)
    type(rfe) :: fold_model
    real(dp), allocatable :: path(:),scores(:,:)
    integer, allocatable :: counts(:)
    integer :: p,width,target,stages,i,j,best,n,nfold
    real(dp),allocatable::totals(:),terms(:)
    type(csr_matrix),optional,intent(in)::stored
    type(csr_matrix)::train,test
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    real(dp),optional,intent(in)::ym(:,:)
    real(dp),allocatable::fit_weight(:),score_weight(:)
    if(present(stored))then
      p=stored%n_cols;n=stored%n_rows
    else
      p=size(x,2);n=size(x,1)
    endif
    if(present(ym))then
      if(present(reg))call validate_recursive_matrix_score_weights(reg,cv_sample_weight)
      call require(.not.associated(self%score_function),'matrix RFECV requires a matrix scoring callback')
      call require(self%scoring=='auto'.or.known_scorer(self%scoring).or.associated(self%matrix_score_function),'unknown RFECV matrix scorer')
    else
      call require(.not.associated(self%matrix_score_function),'vector RFECV requires a vector scoring callback')
      call validate_recursive_scorer(self%scoring,self%score_function)
    endif
    call require(p>=2,'RFE requires at least two input features')
    call require(self%min_features_to_select>=1,'RFECV minimum feature count must be positive')
    width=elimination_step(self,p); target=min(p,self%min_features_to_select)
    stages=(p-target+width-1)/width+1
    if(allocated(self%cv_splits))then
      folds=self%cv_splits
      call require(size(folds)>0,'RFECV explicit CV plan is empty')
      do i=1,size(folds)
        call require(allocated(folds(i)%train).and.allocated(folds(i)%test),'RFECV CV indices must be allocated')
        call require(size(folds(i)%train)>0,'RFECV CV training fold is empty')
        call require(all(folds(i)%train>=1).and.all(folds(i)%train<=n),'RFECV train index out of bounds')
        call require(all(folds(i)%test>=1).and.all(folds(i)%test<=n),'RFECV test index out of bounds')
      enddo
    else if(present(reg)) then
      splitter%n_splits=self%cv; folds=splitter%split(n)
    else if(present(ym))then
      if(size(ym,2)==1)then
        folds=classification_folds(nint(ym(:,1)),self%cv)
      else
        splitter%n_splits=self%cv;folds=splitter%split(n)
      endif
    else
      folds=classification_folds(yc,self%cv)
    end if
    nfold=size(folds);allocate(scores(stages,nfold))
    if(present(ym))then
      call validate_weights(n,sample_weight)
      if(present(cv_sample_weight))call require(size(cv_sample_weight)==n,'RFECV scoring weight count mismatch')
    else if(present(yr))then
      call validate_weights(size(yr),sample_weight)
      if(present(cv_sample_weight))call require(size(cv_sample_weight)==size(yr),'RFECV scoring weight count mismatch')
    else
      call validate_weights(size(yc),sample_weight)
      if(present(cv_sample_weight))call require(size(cv_sample_weight)==size(yc),'RFECV scoring weight count mismatch')
    endif
    fold_model%step=self%step
    fold_model%importance_getter=self%importance_getter
    fold_model%importance_function=>self%importance_function
    do i=1,nfold
      if(present(sample_weight))fit_weight=sample_weight(folds(i)%train)
      if(present(cv_sample_weight))score_weight=cv_sample_weight(folds(i)%test)
      if(present(stored))then
        train=sparse_rows(stored,folds(i)%train);test=sparse_rows(stored,folds(i)%test)
        if(present(ym))then
          call run_elimination(fold_model,target=target,stored=train,ym=ym(folds(i)%train,:),reg=reg,clf=clf, &
            test_stored=test,test_ym=ym(folds(i)%test,:),path=path,counts=counts,sample_weight=fit_weight,test_weight=score_weight, &
            scoring=self%scoring,matrix_score_function=self%matrix_score_function)
        else if(present(reg))then
          call run_elimination(fold_model,target=target,stored=train,yr=yr(folds(i)%train),reg=reg, &
            test_stored=test,test_yr=yr(folds(i)%test),path=path,counts=counts,sample_weight=fit_weight,test_weight=score_weight,scoring=self%scoring,score_function=self%score_function)
        else
          call run_elimination(fold_model,target=target,stored=train,yc=yc(folds(i)%train),clf=clf, &
            test_stored=test,test_yc=yc(folds(i)%test),path=path,counts=counts,sample_weight=fit_weight,test_weight=score_weight,scoring=self%scoring,score_function=self%score_function)
        endif
      else if(present(ym))then
        call run_elimination(fold_model,x(folds(i)%train,:),target,ym=ym(folds(i)%train,:),reg=reg,clf=clf, &
          test_x=x(folds(i)%test,:),test_ym=ym(folds(i)%test,:),path=path,counts=counts,sample_weight=fit_weight,test_weight=score_weight, &
          scoring=self%scoring,matrix_score_function=self%matrix_score_function)
      else if(present(reg)) then
        call run_elimination(fold_model,x(folds(i)%train,:),target,yr=yr(folds(i)%train),reg=reg, &
          test_x=x(folds(i)%test,:),test_yr=yr(folds(i)%test),path=path,counts=counts,sample_weight=fit_weight,test_weight=score_weight,scoring=self%scoring,score_function=self%score_function)
      else
        call run_elimination(fold_model,x(folds(i)%train,:),target,yc=yc(folds(i)%train),clf=clf, &
          test_x=x(folds(i)%test,:),test_yc=yc(folds(i)%test),path=path,counts=counts,sample_weight=fit_weight,test_weight=score_weight,scoring=self%scoring,score_function=self%score_function)
      end if
      scores(:,i)=path(stages:1:-1)
    end do
    self%cv_results_%n_features=counts(stages:1:-1)
    self%cv_results_%split_test_score=scores
    if(allocated(self%cv_results_%mean_test_score))deallocate(self%cv_results_%mean_test_score)
    if(allocated(self%cv_results_%std_test_score))deallocate(self%cv_results_%std_test_score)
    allocate(totals(stages),terms(nfold))
    allocate(self%cv_results_%mean_test_score(stages),self%cv_results_%std_test_score(stages))
    do j=1,stages
      totals(j)=ieee_total(scores(j,:))
      self%cv_results_%mean_test_score(j)=ieee_quotient(totals(j),real(nfold,dp))
      do i=1,nfold
        terms(i)=ieee_difference(scores(j,i),self%cv_results_%mean_test_score(j))
        terms(i)=ieee_product(terms(i),terms(i))
      enddo
      self%cv_results_%std_test_score(j)=sqrt(ieee_quotient(ieee_total(terms),real(nfold,dp)))
    enddo
    best=ieee_argmax(totals);target=self%cv_results_%n_features(best)
    call run_elimination(self,x,target,yr,yc,reg,clf,stored=stored,sample_weight=sample_weight,ym=ym)
  end subroutine
  recursive function classification_folds(y,n)result(folds)
    integer,intent(in)::y(:),n
    type(index_split),allocatable::folds(:)
    type(stratified_kfold)::splitter
    splitter%n_splits=n;folds=splitter%split(y)
  end function
  recursive function rfe_reg_fit_transform(self,x,y,estimator,feature_names,sample_weight,cv_sample_weight) result(z)
    class(rfe), intent(inout) :: self
    real(dp), intent(in) :: x(:,:),y(:)
    class(*),optional, intent(in) :: estimator
    real(dp), allocatable :: z(:,:)
    character(*),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    call self%fit(x,y,estimator,feature_names,sample_weight,cv_sample_weight); z=self%transform(x)
  end function
  recursive function rfe_class_fit_transform(self,x,y,estimator,feature_names,sample_weight,cv_sample_weight) result(z)
    class(rfe), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    class(*),optional, intent(in) :: estimator
    real(dp), allocatable :: z(:,:)
    character(*),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    call self%fit(x,y,estimator,feature_names,sample_weight,cv_sample_weight); z=self%transform(x)
  end function
  recursive function rfe_transform(self,x) result(z)
    class(rfe), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: z(:,:)
    integer :: j
    call require(allocated(self%support_),'RFE is not fitted'); call check_feature_shape(x)
    if(.not.selector_allows_nan(self))call check_x(x)
    call require(size(x,2)==size(self%support_),'RFE feature count mismatch')
    z=x(:,pack([(j,j=1,size(x,2))],self%support_))
  end function
  recursive function rfe_inverse(self,x) result(z)
    class(rfe), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: z(:,:)
    integer :: j
    call require(allocated(self%support_),'RFE is not fitted'); call check_x(x)
    call require(size(x,2)==count(self%support_),'RFE inverse feature count mismatch')
    allocate(z(size(x,1),size(self%support_))); z=0
    z(:,pack([(j,j=1,size(self%support_))],self%support_))=x
  end function
  recursive function rfe_support(self) result(mask)
    class(rfe), intent(in) :: self
    logical, allocatable :: mask(:)
    call require(allocated(self%support_),'RFE is not fitted'); mask=self%support_
  end function
  recursive function rfe_predict(self,x) result(y)
    class(rfe), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: y(:)
    call require(allocated(self%estimator_).and..not.self%is_classifier_,'RFE has no fitted regression estimator')
    y=recursive_regression(self%estimator_,x=self%transform(x))
  end function
  recursive function rfe_predict_classes(self,x) result(y)
    class(rfe), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, allocatable :: y(:)
    call require(allocated(self%estimator_).and.self%is_classifier_,'RFE has no fitted classifier')
    y=recursive_labels(self%estimator_,x=self%transform(x))
  end function
  recursive function rfe_proba(self,x) result(prob)
    class(rfe), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: prob(:,:)
    call require(allocated(self%estimator_).and.self%is_classifier_,'RFE has no fitted classifier')
    prob=recursive_probabilities(self%estimator_,x=self%transform(x))
  end function
  recursive function rfe_decision(self,x) result(z)
    class(rfe), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: z(:,:)
    call require(allocated(self%estimator_).and.self%is_classifier_,'RFE has no fitted classifier')
    z=recursive_decisions(self%estimator_,x=self%transform(x))
  end function
  recursive function rfe_log_proba(self,x)result(value)
    class(rfe),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::value(:,:)
    type(matrix_prediction)::response
    call require(allocated(self%estimator_).and.self%is_classifier_,'RFE has no fitted classifier')
    response=classifier_matrix_response(self%estimator_,self%transform(x),'predict_log_proba')
    value=response%values
  end function
  recursive real(dp)function public_recursive_score(self,x,stored,yr,yi,sample_weight)result(value)
    class(rfe),intent(in)::self
    real(dp),optional,intent(in)::x(:,:),yr(:),sample_weight(:)
    integer,optional,intent(in)::yi(:)
    type(csr_matrix),optional,intent(in)::stored
    select type(self)
    class is(rfecv)
      if(associated(self%score_function))then
        value=self%score_function(self,x,stored,yr,yi,sample_weight);return
      endif
      if(present(stored))then
        value=recursive_cv_score(self%estimator_,self%scoring,self%score_function,stored=self%transform(stored),yr=yr,yi=yi,sample_weight=sample_weight)
      else
        value=recursive_cv_score(self%estimator_,self%scoring,self%score_function,x=self%transform(x),yr=yr,yi=yi,sample_weight=sample_weight)
      endif
      return
    end select
    if(present(stored))then
      value=recursive_score(self%estimator_,stored=self%transform(stored),yr=yr,yi=yi,sample_weight=sample_weight)
    else
      value=recursive_score(self%estimator_,x=self%transform(x),yr=yr,yi=yi,sample_weight=sample_weight)
    endif
  end function
  recursive real(dp) function rfe_reg_score(self,x,y,sample_weight) result(s)
    class(rfe), intent(in) :: self
    real(dp), intent(in) :: x(:,:),y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    call check_feature_shape(x,size(y)); call check_x(reshape(y,[size(y),1]))
    if(self%is_classifier_)then
      s=public_recursive_score(self,x=x,yi=recursive_class_targets(y),sample_weight=sample_weight);return
    endif
    call require(allocated(self%estimator_).and..not.self%is_classifier_,'RFE has no fitted regression estimator')
    s=public_recursive_score(self,x=x,yr=y,sample_weight=sample_weight)
  end function
  recursive real(dp) function rfe_class_score(self,x,y,sample_weight) result(s)
    class(rfe), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    call check_feature_shape(x,size(y))
    if(allocated(self%estimator_).and..not.self%is_classifier_)then
      s=public_recursive_score(self,x=x,yr=real(y,dp),sample_weight=sample_weight);return
    endif
    call require(allocated(self%estimator_).and.self%is_classifier_,'RFE has no fitted classifier')
    s=public_recursive_score(self,x=x,yi=y,sample_weight=sample_weight)
  end function
  recursive function rfe_indices(self)result(ids)
    class(rfe),intent(in)::self
    integer,allocatable::ids(:)
    integer::i
    call require(allocated(self%support_),'RFE is not fitted')
    ids=pack([(i,i=1,size(self%support_))],self%support_)
  end function
  recursive function rfe_transform_csr(self,x)result(z)
    class(rfe),intent(in)::self
    type(csr_matrix),intent(in)::x
    type(csr_matrix)::z,active
    integer,allocatable::ids(:)
    ids=self%get_support_indices();active=csr_active_prefix(x)
    call require(x%n_rows>0.and.x%n_cols>0,'X must be nonempty')
    call require(x%n_cols==self%n_features_in_,'RFE feature count mismatch')
    if(.not.selector_allows_nan(self)) &
      call require(all(ieee_is_finite(active%data)),'X contains NaN or infinity')
    z=csr_columns(active,ids)
  end function
  recursive function rfe_transform_csc(self,x)result(z)
    class(rfe),intent(in)::self
    type(csc_matrix),intent(in)::x
    type(csr_matrix)::z
    z=self%transform(csr_from_csc(x))
  end function
  recursive function rfe_inverse_csr(self,x)result(z)
    class(rfe),intent(in)::self
    type(csr_matrix),intent(in)::x
    type(csc_matrix)::z
    z=self%inverse_transform(csc_from_csr(x))
  end function
  recursive function rfe_inverse_csc(self,x)result(z)
    class(rfe),intent(in)::self
    type(csc_matrix),intent(in)::x
    type(csc_matrix)::z
    integer,allocatable::ids(:),counts(:)
    integer::i
    ids=self%get_support_indices();call x%validate()
    call require(x%n_cols>0.and.x%n_cols==size(ids),'RFE inverse feature count mismatch')
    allocate(counts(self%n_features_in_));counts=0;counts(ids)=x%indptr(2:)-x%indptr(:x%n_cols)
    z%n_rows=x%n_rows;z%n_cols=self%n_features_in_;allocate(z%indptr(z%n_cols+1));z%indptr(1)=1
    do i=1,z%n_cols;z%indptr(i+1)=z%indptr(i)+counts(i);enddo
    z%data=x%data(:x%nnz());z%indices=x%indices(:x%nnz())
  end function
  recursive subroutine rfe_csr_reg_fit(self,x,y,estimator,feature_names,sample_weight,cv_sample_weight)
    class(rfe),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    class(*),optional,intent(in)::estimator
    type(csr_matrix)::active
    character(*),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    class(*),allocatable::configured
    call require(.not.present(cv_sample_weight),'RFE has no CV scoring weights')
    call configured_estimator(self,estimator,configured)
    call validate_names(x%n_cols,feature_names)
    if(recursive_supported(configured,.true.))then
      call self%fit(x,recursive_class_targets(y),configured,feature_names,sample_weight,cv_sample_weight);self%fit_override_=present(estimator);return
    endif
    active=csr_active_prefix(x)
    call run_elimination(self,target=selection_target(self,active%n_cols),stored=active,yr=y,reg=configured,sample_weight=sample_weight)
    call record_names(self,feature_names)
  end subroutine
  recursive function rfe_csr_reg_ft(self,x,y,estimator,feature_names,sample_weight,cv_sample_weight)result(z)
    class(rfe),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    class(*),optional,intent(in)::estimator
    type(csr_matrix)::z
    character(*),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    call self%fit(x,y,estimator,feature_names,sample_weight,cv_sample_weight);z=self%transform(x)
  end function
  recursive subroutine rfe_csr_class_fit(self,x,y,estimator,feature_names,sample_weight,cv_sample_weight)
    class(rfe),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    class(*),optional,intent(in)::estimator
    type(csr_matrix)::active
    character(*),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    class(*),allocatable::configured
    call require(.not.present(cv_sample_weight),'RFE has no CV scoring weights')
    call configured_estimator(self,estimator,configured)
    call validate_names(x%n_cols,feature_names)
    if(recursive_supported(configured,.false.))then
      call self%fit(x,real(y,dp),configured,feature_names,sample_weight,cv_sample_weight);self%fit_override_=present(estimator);return
    endif
    active=csr_active_prefix(x)
    call run_elimination(self,target=selection_target(self,active%n_cols),stored=active,yc=y,clf=configured,sample_weight=sample_weight)
    call record_names(self,feature_names)
  end subroutine
  recursive function rfe_csr_class_ft(self,x,y,estimator,feature_names,sample_weight,cv_sample_weight)result(z)
    class(rfe),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    class(*),optional,intent(in)::estimator
    type(csr_matrix)::z
    character(*),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    call self%fit(x,y,estimator,feature_names,sample_weight,cv_sample_weight);z=self%transform(x)
  end function
  recursive subroutine rfe_csc_reg_fit(self,x,y,estimator,feature_names,sample_weight,cv_sample_weight)
    class(rfe),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    class(*),optional,intent(in)::estimator
    type(csr_matrix)::active
    character(*),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    class(*),allocatable::configured
    call require(.not.present(cv_sample_weight),'RFE has no CV scoring weights')
    call configured_estimator(self,estimator,configured)
    call validate_names(x%n_cols,feature_names)
    if(recursive_supported(configured,.true.))then
      call self%fit(x,recursive_class_targets(y),configured,feature_names,sample_weight,cv_sample_weight);self%fit_override_=present(estimator);return
    endif
    active=csr_from_csc(x)
    call run_elimination(self,target=selection_target(self,active%n_cols),stored=active,yr=y,reg=configured,sample_weight=sample_weight)
    call record_names(self,feature_names)
  end subroutine
  recursive function rfe_csc_reg_ft(self,x,y,estimator,feature_names,sample_weight,cv_sample_weight)result(z)
    class(rfe),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    class(*),optional,intent(in)::estimator
    type(csr_matrix)::z
    character(*),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    call self%fit(x,y,estimator,feature_names,sample_weight,cv_sample_weight);z=self%transform(x)
  end function
  recursive subroutine rfe_csc_class_fit(self,x,y,estimator,feature_names,sample_weight,cv_sample_weight)
    class(rfe),intent(inout)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:)
    class(*),optional,intent(in)::estimator
    type(csr_matrix)::active
    character(*),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    class(*),allocatable::configured
    call require(.not.present(cv_sample_weight),'RFE has no CV scoring weights')
    call configured_estimator(self,estimator,configured)
    call validate_names(x%n_cols,feature_names)
    if(recursive_supported(configured,.false.))then
      call self%fit(x,real(y,dp),configured,feature_names,sample_weight,cv_sample_weight);self%fit_override_=present(estimator);return
    endif
    active=csr_from_csc(x)
    call run_elimination(self,target=selection_target(self,active%n_cols),stored=active,yc=y,clf=configured,sample_weight=sample_weight)
    call record_names(self,feature_names)
  end subroutine
  recursive function rfe_csc_class_ft(self,x,y,estimator,feature_names,sample_weight,cv_sample_weight)result(z)
    class(rfe),intent(inout)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:)
    class(*),optional,intent(in)::estimator
    type(csr_matrix)::z
    character(*),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    call self%fit(x,y,estimator,feature_names,sample_weight,cv_sample_weight);z=self%transform(x)
  end function
  recursive subroutine rfecv_csr_reg_fit(self,x,y,estimator,feature_names,sample_weight,cv_sample_weight)
    class(rfecv),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    class(*),optional,intent(in)::estimator
    type(csr_matrix)::active
    character(*),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    class(*),allocatable::configured
    call configured_estimator(self,estimator,configured)
    call validate_names(x%n_cols,feature_names)
    if(recursive_supported(configured,.true.))then
      call self%fit(x,recursive_class_targets(y),configured,feature_names,sample_weight,cv_sample_weight);self%fit_override_=present(estimator);return
    endif
    active=csr_active_prefix(x)
    call require(active%n_rows>0.and.active%n_cols>0,'X must be nonempty')
    call require(active%n_rows==size(y),'X and y sample counts differ')
    if(.not.allocated(self%cv_splits))call require(self%cv>=2.and.self%cv<=size(y),'invalid KFold n_splits')
    call run_cv(self,stored=active,yr=y,reg=configured,sample_weight=sample_weight,cv_sample_weight=cv_sample_weight)
    call record_names(self,feature_names)
  end subroutine
  recursive subroutine rfecv_csr_class_fit(self,x,y,estimator,feature_names,sample_weight,cv_sample_weight)
    class(rfecv),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    class(*),optional,intent(in)::estimator
    type(csr_matrix)::active
    character(*),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    class(*),allocatable::configured
    call configured_estimator(self,estimator,configured)
    call validate_names(x%n_cols,feature_names)
    if(recursive_supported(configured,.false.))then
      call self%fit(x,real(y,dp),configured,feature_names,sample_weight,cv_sample_weight);self%fit_override_=present(estimator);return
    endif
    active=csr_active_prefix(x)
    call require(active%n_rows>0.and.active%n_cols>0,'X must be nonempty')
    call require(active%n_rows==size(y),'X and y sample counts differ')
    if(.not.allocated(self%cv_splits))call require(self%cv>=2.and.self%cv<=size(y),'invalid RFECV classification cv')
    call run_cv(self,stored=active,yc=y,clf=configured,sample_weight=sample_weight,cv_sample_weight=cv_sample_weight)
    call record_names(self,feature_names)
  end subroutine
  recursive subroutine rfecv_csc_reg_fit(self,x,y,estimator,feature_names,sample_weight,cv_sample_weight)
    class(rfecv),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    class(*),optional,intent(in)::estimator
    type(csr_matrix)::active
    character(*),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    class(*),allocatable::configured
    call configured_estimator(self,estimator,configured)
    call validate_names(x%n_cols,feature_names)
    if(recursive_supported(configured,.true.))then
      call self%fit(x,recursive_class_targets(y),configured,feature_names,sample_weight,cv_sample_weight);self%fit_override_=present(estimator);return
    endif
    active=csr_from_csc(x)
    call require(active%n_rows>0.and.active%n_cols>0,'X must be nonempty')
    call require(active%n_rows==size(y),'X and y sample counts differ')
    if(.not.allocated(self%cv_splits))call require(self%cv>=2.and.self%cv<=size(y),'invalid KFold n_splits')
    call run_cv(self,stored=active,yr=y,reg=configured,sample_weight=sample_weight,cv_sample_weight=cv_sample_weight)
    call record_names(self,feature_names)
  end subroutine
  recursive subroutine rfecv_csc_class_fit(self,x,y,estimator,feature_names,sample_weight,cv_sample_weight)
    class(rfecv),intent(inout)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:)
    class(*),optional,intent(in)::estimator
    type(csr_matrix)::active
    character(*),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    class(*),allocatable::configured
    call configured_estimator(self,estimator,configured)
    call validate_names(x%n_cols,feature_names)
    if(recursive_supported(configured,.false.))then
      call self%fit(x,real(y,dp),configured,feature_names,sample_weight,cv_sample_weight);self%fit_override_=present(estimator);return
    endif
    active=csr_from_csc(x)
    call require(active%n_rows>0.and.active%n_cols>0,'X must be nonempty')
    call require(active%n_rows==size(y),'X and y sample counts differ')
    if(.not.allocated(self%cv_splits))call require(self%cv>=2.and.self%cv<=size(y),'invalid RFECV classification cv')
    call run_cv(self,stored=active,yc=y,clf=configured,sample_weight=sample_weight,cv_sample_weight=cv_sample_weight)
    call record_names(self,feature_names)
  end subroutine
  recursive function rfe_predict_csr(self,x)result(value)
    class(rfe),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::value(:)
    call require(allocated(self%estimator_).and..not.self%is_classifier_,'RFE has no fitted regression estimator')
    value=recursive_regression(self%estimator_,stored=self%transform(x))
  end function
  recursive function rfe_predict_csc(self,x)result(value)
    class(rfe),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp),allocatable::value(:)
    value=self%predict(csr_from_csc(x))
  end function
  recursive function rfe_predict_classes_csr(self,x)result(value)
    class(rfe),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer,allocatable::value(:)
    call require(allocated(self%estimator_).and.self%is_classifier_,'RFE has no fitted classifier')
    value=recursive_labels(self%estimator_,stored=self%transform(x))
  end function
  recursive function rfe_predict_classes_csc(self,x)result(value)
    class(rfe),intent(in)::self
    type(csc_matrix),intent(in)::x
    integer,allocatable::value(:)
    value=self%predict_classes(csr_from_csc(x))
  end function
  recursive function rfe_proba_csr(self,x)result(value)
    class(rfe),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::value(:,:)
    call require(allocated(self%estimator_).and.self%is_classifier_,'RFE has no fitted classifier')
    value=recursive_probabilities(self%estimator_,stored=self%transform(x))
  end function
  recursive function rfe_proba_csc(self,x)result(value)
    class(rfe),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp),allocatable::value(:,:)
    value=self%predict_proba(csr_from_csc(x))
  end function
  recursive function rfe_log_proba_csr(self,x)result(value)
    class(rfe),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::value(:,:)
    type(matrix_prediction)::response
    call require(allocated(self%estimator_).and.self%is_classifier_,'RFE has no fitted classifier')
    response=classifier_matrix_response(self%estimator_,self%transform(x),'predict_log_proba')
    value=response%values
  end function
  recursive function rfe_log_proba_csc(self,x)result(value)
    class(rfe),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp),allocatable::value(:,:)
    value=self%predict_log_proba(csr_from_csc(x))
  end function
  recursive function rfe_decision_csr(self,x)result(value)
    class(rfe),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::value(:,:)
    call require(allocated(self%estimator_).and.self%is_classifier_,'RFE has no fitted classifier')
    value=recursive_decisions(self%estimator_,stored=self%transform(x))
  end function
  recursive function rfe_decision_csc(self,x)result(value)
    class(rfe),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp),allocatable::value(:,:)
    value=self%decision_function(csr_from_csc(x))
  end function
  recursive real(dp)function rfe_csr_reg_score(self,x,y,sample_weight)result(value)
    class(rfe),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    call require(x%n_rows==size(y),'X and y sample counts differ')
    if(self%is_classifier_)then
      value=public_recursive_score(self,stored=x,yi=recursive_class_targets(y),sample_weight=sample_weight);return
    endif
    call require(allocated(self%estimator_).and..not.self%is_classifier_,'RFE has no fitted regression estimator')
    value=public_recursive_score(self,stored=x,yr=y,sample_weight=sample_weight)
  end function
  recursive real(dp)function rfe_csr_class_score(self,x,y,sample_weight)result(value)
    class(rfe),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    call require(x%n_rows==size(y),'X and y sample counts differ')
    if(allocated(self%estimator_).and..not.self%is_classifier_)then
      value=public_recursive_score(self,stored=x,yr=real(y,dp),sample_weight=sample_weight);return
    endif
    call require(allocated(self%estimator_).and.self%is_classifier_,'RFE has no fitted classifier')
    value=public_recursive_score(self,stored=x,yi=y,sample_weight=sample_weight)
  end function
  recursive real(dp)function rfe_csc_reg_score(self,x,y,sample_weight)result(value)
    class(rfe),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    value=self%score(csr_from_csc(x),y,sample_weight)
  end function
  recursive real(dp)function rfe_csc_class_score(self,x,y,sample_weight)result(value)
    class(rfe),intent(in)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    value=self%score(csr_from_csc(x),y,sample_weight)
  end function
end module
