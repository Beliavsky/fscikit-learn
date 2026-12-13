! Sequential selection: sklearn 1.6.1 feature_selection/_sequential.py (BSD-3-Clause).
! Native storage, scoring and typed adapters are original MIT integration.
module sklearn_sequential_selection
  use sklearn_transformer_protocol,only:dense_transformer
  use sklearn_response_storage,only:matrix_prediction
  use sklearn_classifier_response_scoring,only:is_classifier_response_scorer,classifier_response_values_score
  use sklearn_named_metrics,only:named_regression_matrix_score,named_matrix_label_score
  use sklearn_common,only:dp,require,label_index
  use sklearn_model_selection,only:index_split
  use sklearn_fold_splitters,only:kfold,stratified_kfold
  use sklearn_base_dispatch,only:base_supported,train_classifier,train_regressor,labels,regression, &
    probabilities,decisions,base_classes,base_decision,base_proba
  use sklearn_sparse_leaf_dispatch,only:sparse_leaf_supported,sparse_train_classifier,sparse_train_regressor, &
    sparse_labels,sparse_regression,sparse_probabilities,sparse_decisions
  use sklearn_sparse,only:csr_matrix
  use sklearn_csc,only:csc_matrix,csr_from_csc,csc_from_csr,csr_active_prefix
  use sklearn_sparse_indexing,only:csr_columns
  use sklearn_libsvm_sparse,only:sparse_rows
  use sklearn_sgd_clone,only:reset_sgd_fit
  use sklearn_mlp_adapters,only:reset_mlp_fit
  use sklearn_classic_gradient_boosting,only:reset_boosting_fit
  use sklearn_svm_clone,only:reset_svm_regression_clone
  use sklearn_svm,only:reset_svc_fit,svc,nu_svc
  use sklearn_nu_classification,only:reset_nu_svc_fit
  use sklearn_ridge_classification,only:ridge_classifier
  use sklearn_linear_model,only:tweedie_regressor
  use sklearn_metrics,only:accuracy_score,r2_score,roc_auc_score,average_precision_score,top_k_accuracy_score, &
    brier_score_loss,log_loss
  use sklearn_named_metrics,only:is_clustering_scorer,named_clustering_score,known_scorer,is_regression_scorer,named_regression_score,named_label_score
  use sklearn_feature_extraction,only:feature_string
  use sklearn_boosting_loss,only:boosting_sum
  use sklearn_ieee_math,only:ieee_difference,ieee_quotient
  use sklearn_matrix_regression,only:matrix_regressor_supported,fit_matrix_regressor,reset_matrix_regressor_clone
  use sklearn_matrix_classification,only:matrix_classifier_supported,fit_matrix_classifier,classifier_integer_labels
  use sklearn_recursive_scoring,only:recursive_matrix_cv_scorer,recursive_matrix_cv_score,recursive_cv_scorer,recursive_cv_score
  use sklearn_recursive_bases,only:recursive_reset,recursive_train,recursive_score,recursive_supported,recursive_allows_nan
  use sklearn_hist_gradient_boosting,only:hist_gradient_boosting_regressor,hist_gradient_boosting_classifier
  use sklearn_bagging,only:bagging_regressor,bagging_classifier
  use sklearn_ensemble,only:random_forest_regressor,random_forest_classifier
  use sklearn_multitask,only:multi_task_elastic_net,multi_task_lasso
  use sklearn_sequential_unsupervised,only:selection_unsupervised_supported,selection_unsupervised_fit,selection_unsupervised_score_mutable
  use sklearn_feature_storage,only:composition_matrix
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_is_nan,ieee_value,ieee_quiet_nan,ieee_negative_inf
  implicit none
  private
  public::sequential_feature_selector,reset_sequential_fit
  abstract interface
    real(dp)function selection_scorer(model,x,stored,yr,yi)result(value)
      import dp,csr_matrix
      class(*),intent(in)::model
      real(dp),optional,intent(in)::x(:,:),yr(:)
      type(csr_matrix),optional,intent(in)::stored
      integer,optional,intent(in)::yi(:)
    end function
  end interface
  type::sequential_feature_selector
    class(*),allocatable::estimator
    integer::n_features_to_select=0,cv=5,n_features_in_=0,n_features_to_select_=0
    character(8)::direction='forward'
    character(64)::scoring='auto'
    logical::use_tol=.false.,use_fraction=.false.
    real(dp)::tol=0,feature_fraction=.5_dp
    logical,allocatable::support_(:)
    type(index_split),allocatable::cv_splits(:)
    procedure(selection_scorer),pointer,nopass::score_function=>null()
    procedure(recursive_cv_scorer),pointer,nopass::weighted_score_function=>null()
    procedure(recursive_matrix_cv_scorer),pointer,nopass::matrix_score_function=>null()
    logical,private::allow_nan_=.false.,fit_override_=.false.
  contains
    procedure,private::fit_dense_real,fit_dense_integer,fit_csr_real,fit_csr_integer,fit_csc_real,fit_csc_integer
    generic::fit=>fit_dense_real,fit_dense_integer,fit_csr_real,fit_csr_integer,fit_csc_real,fit_csc_integer
    procedure,private::ft_dense_real,ft_dense_integer,ft_csr_real,ft_csr_integer,ft_csc_real,ft_csc_integer
    generic::fit_transform=>ft_dense_real,ft_dense_integer,ft_csr_real,ft_csr_integer,ft_csc_real,ft_csc_integer
    procedure,private::fit_matrix_dense,fit_matrix_csr,fit_matrix_csc,fit_im_dense,fit_im_csr,fit_im_csc
    generic::fit=>fit_matrix_dense,fit_matrix_csr,fit_matrix_csc,fit_im_dense,fit_im_csr,fit_im_csc
    procedure,private::ft_matrix_dense,ft_matrix_csr,ft_matrix_csc,ft_im_dense,ft_im_csr,ft_im_csc
    generic::fit_transform=>ft_matrix_dense,ft_matrix_csr,ft_matrix_csc,ft_im_dense,ft_im_csr,ft_im_csc
    procedure,private::fit_without_target_dense,fit_without_target_csr,fit_without_target_csc
    generic::fit=>fit_without_target_dense,fit_without_target_csr,fit_without_target_csc
    procedure,private::ft_without_target_dense,ft_without_target_csr,ft_without_target_csc
    generic::fit_transform=>ft_without_target_dense,ft_without_target_csr,ft_without_target_csc
    procedure,private::transform_dense,transform_csr,transform_csc
    generic::transform=>transform_dense,transform_csr,transform_csc
    procedure,private::inverse_dense,inverse_csr,inverse_csc
    generic::inverse_transform=>inverse_dense,inverse_csr,inverse_csc
    procedure::get_support=>support_mask
    procedure::get_support_indices=>support_indices
    procedure::get_feature_names_out=>feature_names
    procedure,private::select_count,select_fraction
    generic::set_n_features_to_select=>select_count,select_fraction
  end type
contains
  subroutine configured_estimator(self,override,model)
    class(sequential_feature_selector),intent(inout)::self
    class(*),optional,intent(in)::override
    class(*),allocatable,intent(out)::model
    self%fit_override_=present(override)
    if(present(override))then
      allocate(model,source=override)
    else
      call require(allocated(self%estimator),'SequentialFeatureSelector estimator is unallocated')
      allocate(model,source=self%estimator)
    endif
  end subroutine
  subroutine reset_sequential_fit(model)
    class(*),intent(inout)::model
    select type(model)
    type is(sequential_feature_selector)
      if(allocated(model%support_))deallocate(model%support_)
      model%n_features_in_=0;model%n_features_to_select_=0;model%allow_nan_=.false.;model%fit_override_=.false.
    end select
  end subroutine
  subroutine select_count(self,value)
    class(sequential_feature_selector),intent(inout)::self
    integer,intent(in)::value
    call require(value>=0,'SequentialFeatureSelector count must be nonnegative')
    self%n_features_to_select=value;self%use_fraction=.false.
  end subroutine
  subroutine select_fraction(self,value)
    class(sequential_feature_selector),intent(inout)::self
    real(dp),intent(in)::value
    call require(ieee_is_finite(value),'SequentialFeatureSelector fraction must be finite')
    call require(value>0.and.value<=1,'SequentialFeatureSelector fraction must lie in (0,1]')
    self%feature_fraction=value;self%use_fraction=.true.
  end subroutine
  logical function estimator_allows_nan(model)result(ok)
    class(*),intent(in)::model
    ok=recursive_allows_nan(model)
    select type(model)
    class is(dense_transformer);ok=model%bridge_allows_nan()
    end select
  end function
  logical function transform_allows_nan(self)result(ok)
    class(sequential_feature_selector),intent(in)::self
    ok=self%allow_nan_
    if(allocated(self%estimator).and..not.self%fit_override_)ok=estimator_allows_nan(self%estimator)
  end function
  subroutine values_valid(values,allow_nan)
    real(dp),intent(in)::values(:)
    logical,intent(in)::allow_nan
    if(.not.allow_nan)call require(all(ieee_is_finite(values)),'X contains NaN or infinity')
  end subroutine
  logical function supported(model,classifier,sparse)result(ok)
    class(*),intent(in)::model
    logical,intent(in)::classifier,sparse
    ok=recursive_supported(model,classifier,sparse)
    select type(model)
    class is(dense_transformer)
      ok=composed_supported(model,classifier)
    end select
  end function
  logical function recursive_adapter_needed(model)result(ok)
    class(*),intent(in)::model
    ok=.false.
    select type(model)
    type is(hist_gradient_boosting_regressor);ok=.true.
    type is(hist_gradient_boosting_classifier);ok=.true.
    type is(bagging_regressor);ok=.true.
    type is(bagging_classifier);ok=.true.
    class is(random_forest_regressor);ok=.true.
    class is(random_forest_classifier);ok=.true.
    end select
  end function
  function integer_targets(y)result(labels)
    real(dp),intent(in)::y(:)
    integer,allocatable::labels(:)
    call require(all(ieee_is_finite(y)),'SequentialFeatureSelector class targets must be finite')
    call require(all(y>=-real(huge(1),dp)-1).and.all(y<=real(huge(1),dp)), &
      'SequentialFeatureSelector class target exceeds native integer range')
    labels=nint(y)
    call require(all(y==real(labels,dp)),'SequentialFeatureSelector class targets must be integral')
  end function
  recursive subroutine fit_core(self,estimator,n,p,x,stored,yr,yi,ym,sample_weight,cv_sample_weight)
    class(sequential_feature_selector),intent(inout)::self
    class(*),intent(in)::estimator
    integer,intent(in)::n,p
    real(dp),optional,intent(in)::x(:,:),yr(:)
    type(csr_matrix),optional,intent(in)::stored
    integer,optional,intent(in)::yi(:)
    real(dp),optional,intent(in)::ym(:,:)
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    type(kfold)::kf
    type(stratified_kfold)::skf
    type(index_split),allocatable::folds(:)
    logical,allocatable::current(:),candidate(:)
    integer,allocatable::ids(:),features(:),classification_target(:)
    real(dp),allocatable::scores(:),design(:,:)
    type(csr_matrix)::sparse_design
    real(dp)::score,best_score,old_score,improvement
    integer::target,iterations,step,j,best,i
    logical::classifier,backward,auto_stop,auto_count,unsupervised
    call require(n>0,'X must be nonempty')
    call require(p>=2,'SequentialFeatureSelector requires at least two features')
    classifier=recursive_supported(estimator,.true.).or.composed_supported(estimator,.true.)
    unsupervised=selection_unsupervised_supported(estimator)
    if(unsupervised)then
      classifier=.false.
    else if(present(ym))then
      classifier=classifier.or.matrix_classifier_supported(estimator)
      call require(classifier.or.matrix_regressor_supported(estimator).or.composed_supported(estimator,.false.),'unsupported SequentialFeatureSelector matrix base')
    else
      call require(recursive_supported(estimator,classifier).or.composed_supported(estimator,classifier),'unsupported SequentialFeatureSelector base')
    endif
    self%allow_nan_=estimator_allows_nan(estimator)
    if(present(stored))then
      call stored%validate();call values_valid(stored%data,self%allow_nan_)
    else
      call values_valid(reshape(x,[size(x)]),self%allow_nan_)
    endif
    call require(self%direction=='forward'.or.self%direction=='backward','unknown sequential selection direction')
    call require(ieee_is_finite(self%tol),'nonfinite sequential selection tolerance')
    if(self%use_tol.and.self%direction=='forward')call require(self%tol>=0,'forward sequential tolerance must be nonnegative')
    call require(self%scoring=='auto'.or.known_scorer(self%scoring).or.associated(self%score_function).or.associated(self%weighted_score_function).or. &
      (present(ym).and.associated(self%matrix_score_function)),'unknown sequential selection scorer')
    if(self%use_fraction)then
      call require(ieee_is_finite(self%feature_fraction),'SequentialFeatureSelector fraction must be finite')
      call require(self%feature_fraction>0.and.self%feature_fraction<=1,'SequentialFeatureSelector fraction must lie in (0,1]')
      target=int(p*self%feature_fraction)
    else
      call require(self%n_features_to_select>=0.and.self%n_features_to_select<p, &
        'SequentialFeatureSelector feature count must be zero (auto) or between 1 and p-1')
      target=self%n_features_to_select
    endif
    auto_count=.not.self%use_fraction.and.self%n_features_to_select==0
    auto_stop=auto_count.and.self%use_tol
    if(auto_count)then
      target=p/2
      if(auto_stop)target=p-1
    endif
    backward=self%direction=='backward';iterations=target
    if(backward.and..not.auto_count)iterations=p-target
    if(iterations>0.and..not.present(ym).and..not.unsupervised)call require(supported(estimator,classifier,present(stored)), &
      'unsupported SequentialFeatureSelector base/storage')
    if(iterations==0)then
      ! Source constructs check_cv, but never materializes folds or validates
      ! y through cross_val_score when the selection loop has no iterations.
      if(.not.allocated(self%cv_splits))then
        call require(self%cv>=2,'invalid KFold n_splits')
        if(classifier.and.present(yr))call require(all(ieee_is_finite(yr)), &
          'SequentialFeatureSelector class targets must be finite')
      endif
      allocate(current(p));current=backward
      self%support_=current;self%n_features_in_=p;self%n_features_to_select_=count(current)
      return
    endif
    if(present(sample_weight))call require(size(sample_weight)==n,'SequentialFeatureSelector sample_weight count mismatch')
    if(present(cv_sample_weight))call require(size(cv_sample_weight)==n,'SequentialFeatureSelector scoring weight count mismatch')
    if(.not.present(ym))then
      call require(.not.(associated(self%score_function).and.associated(self%weighted_score_function)), &
        'SequentialFeatureSelector vector scorer callbacks are mutually exclusive')
      if(associated(self%score_function))call require(.not.present(cv_sample_weight), &
        'SequentialFeatureSelector use weighted_score_function for scoring weights')
    endif
    if(present(ym).and.self%scoring=='auto'.and..not.associated(self%matrix_score_function))then
      ! Source's default _PassthroughScorer constructs inherited metadata
      ! requests even when routing is disabled. These exact 1.6.1 classes
      ! have an invalid check_input request; explicit scorers remain usable.
      select type(estimator)
      type is(multi_task_elastic_net)
        call require(.false.,'Source multi-task default scorer has invalid check_input metadata requests')
      type is(multi_task_lasso)
        call require(.false.,'Source multi-task default scorer has invalid check_input metadata requests')
      end select
    endif
    if(present(ym))then
      call require(size(ym,1)==n,'X and y sample counts differ')
      if(.not.unsupervised)then
        call require(size(ym,2)>0,'SequentialFeatureSelector target matrix must have outputs')
        call values_valid(reshape(ym,[size(ym)]),.false.)
      endif
    else if(present(yr))then
      call require(size(yr)==n,'X and y sample counts differ')
      if(.not.unsupervised)call values_valid(yr,.false.)
    else if(present(yi))then
      call require(size(yi)==n,'X and y sample counts differ')
    else
      call require(unsupervised,'SequentialFeatureSelector supervised estimator requires a target')
    endif
    if(classifier)then
      if(present(ym))then
        block
          integer,allocatable::matrix_labels(:,:)
          matrix_labels=classifier_integer_labels(ym)
          if(size(ym,2)==1)classification_target=matrix_labels(:,1)
        end block
      else if(present(yi))then
        classification_target=yi
      else
        classification_target=integer_targets(yr)
      endif
    endif
    if(allocated(self%cv_splits))then
      folds=self%cv_splits;call require(size(folds)>0,'SequentialFeatureSelector CV plan is empty')
      do i=1,size(folds)
        call require(allocated(folds(i)%train).and.allocated(folds(i)%test),'SequentialFeatureSelector CV indices unallocated')
        call require(size(folds(i)%train)>0.and.size(folds(i)%test)>0,'SequentialFeatureSelector CV fold is empty')
        call require(all(folds(i)%train>=1).and.all(folds(i)%train<=n).and.all(folds(i)%test>=1).and.all(folds(i)%test<=n), &
          'SequentialFeatureSelector CV index out of range')
      enddo
    else if(classifier.and.allocated(classification_target))then
      skf%n_splits=self%cv;folds=skf%split(classification_target)
    else
      kf%n_splits=self%cv;folds=kf%split(n)
    endif
    allocate(current(p),candidate(p),scores(size(folds)));current=.false.;ids=[(j,j=1,p)]
    old_score=ieee_value(0._dp,ieee_negative_inf)
    do step=1,iterations
      best=0;best_score=ieee_value(0._dp,ieee_negative_inf)
      do j=1,p
        if(current(j))cycle
        candidate=current;candidate(j)=.true.
        if(backward)candidate=.not.candidate
        features=pack(ids,candidate)
        if(present(stored))then
          sparse_design=csr_columns(stored,features)
          do i=1,size(folds)
            if(unsupervised)then
              scores(i)=fold_unsupervised_score(self,estimator,folds(i),stored=sparse_design,yr=yr,yi=yi,ym=ym,sample_weight=sample_weight,cv_sample_weight=cv_sample_weight)
            else if(present(ym))then
              scores(i)=fold_matrix_score(self,estimator,folds(i),ym,classifier,stored=sparse_design,sample_weight=sample_weight,cv_sample_weight=cv_sample_weight)
            else if(classifier)then
              scores(i)=fold_score(self,estimator,folds(i),stored=sparse_design,yi=classification_target,sample_weight=sample_weight,cv_sample_weight=cv_sample_weight)
            else
              scores(i)=fold_score(self,estimator,folds(i),stored=sparse_design,yr=yr,sample_weight=sample_weight,cv_sample_weight=cv_sample_weight)
            endif
          enddo
        else
          design=x(:,features)
          do i=1,size(folds)
            if(unsupervised)then
              scores(i)=fold_unsupervised_score(self,estimator,folds(i),x=design,yr=yr,yi=yi,ym=ym,sample_weight=sample_weight,cv_sample_weight=cv_sample_weight)
            else if(present(ym))then
              scores(i)=fold_matrix_score(self,estimator,folds(i),ym,classifier,x=design,sample_weight=sample_weight,cv_sample_weight=cv_sample_weight)
            else if(classifier)then
              scores(i)=fold_score(self,estimator,folds(i),x=design,yi=classification_target,sample_weight=sample_weight,cv_sample_weight=cv_sample_weight)
            else
              scores(i)=fold_score(self,estimator,folds(i),x=design,yr=yr,sample_weight=sample_weight,cv_sample_weight=cv_sample_weight)
            endif
          enddo
        endif
        score=ieee_quotient(boosting_sum(scores),real(size(scores),dp))
        if(best==0)then
          best=j;best_score=score
        else if(.not.ieee_is_nan(score).and..not.ieee_is_nan(best_score))then
          if(score>best_score)then
            best=j;best_score=score
          endif
        endif
      enddo
      if(auto_stop)then
        improvement=ieee_difference(best_score,old_score)
        if(.not.ieee_is_nan(improvement))then
          if(improvement<self%tol)exit
        endif
      endif
      current(best)=.true.;old_score=best_score
    enddo
    if(backward)current=.not.current
    self%support_=current;self%n_features_in_=p;self%n_features_to_select_=count(current)
  end subroutine
  recursive real(dp)function fold_unsupervised_score(self,estimator,fold,x,stored,yr,yi,ym,sample_weight,cv_sample_weight)result(score)
    class(sequential_feature_selector),intent(in)::self
    class(*),intent(in)::estimator
    type(index_split),intent(in)::fold
    real(dp),optional,intent(in)::x(:,:),yr(:),ym(:,:),sample_weight(:),cv_sample_weight(:)
    integer,optional,intent(in)::yi(:)
    type(csr_matrix),optional,intent(in)::stored
    class(*),allocatable::model
    type(composition_matrix)::train,test
    real(dp),allocatable::fit_weight(:),score_weight(:),target(:),matrix(:,:)
    integer,allocatable::classes(:)
    allocate(model,source=estimator)
    if(present(stored))then
      train%sparse=sparse_rows(stored,fold%train);test%sparse=sparse_rows(stored,fold%test)
    else
      train%dense=x(fold%train,:);test%dense=x(fold%test,:)
    endif
    if(present(sample_weight))fit_weight=sample_weight(fold%train)
    if(present(cv_sample_weight))score_weight=cv_sample_weight(fold%test)
    if(present(yr))target=yr(fold%test)
    if(present(yi))classes=yi(fold%test)
    if(present(ym))matrix=ym(fold%test,:)
    call selection_unsupervised_fit(model,train,fit_weight)
    if(present(ym).and.associated(self%matrix_score_function))then
      score=self%matrix_score_function(model,matrix,test%dense,test%sparse,score_weight)
    else if(.not.present(ym).and.associated(self%weighted_score_function))then
      score=self%weighted_score_function(model,test%dense,test%sparse,target,classes,score_weight)
    else if(.not.present(ym).and.associated(self%score_function))then
      score=self%score_function(model,test%dense,test%sparse,target,classes)
    else
      score=selection_unsupervised_score_mutable(model,self%scoring,test,target,classes,matrix,score_weight)
    endif
  end function
  logical function composed_supported(model,classifier)result(ok)
    class(*),intent(in)::model
    logical,intent(in)::classifier
    ok=.false.
    select type(model)
    class is(dense_transformer)
      if(classifier)then
        ok=model%bridge_kind()==1.and.model%bridge_supports('fit_classification')
      else
        ok=model%bridge_kind()==2.and.model%bridge_supports('fit_regression')
      end if
    end select
  end function
  recursive real(dp)function fold_composed_score(self,estimator,fold,x,stored,yr,yi,ym,sample_weight,cv_sample_weight)result(score)
    class(sequential_feature_selector),intent(in)::self
    class(dense_transformer),intent(in)::estimator
    type(index_split),intent(in)::fold
    real(dp),optional,intent(in)::x(:,:),yr(:),ym(:,:),sample_weight(:),cv_sample_weight(:)
    integer,optional,intent(in)::yi(:)
    type(csr_matrix),optional,intent(in)::stored
    class(dense_transformer),allocatable::model
    type(composition_matrix)::train,test
    type(matrix_prediction)::metadata,response
    real(dp),allocatable::fit_weight(:),score_weight(:),truth(:,:)
    integer,allocatable::labels(:,:)
    logical::classifier,decision
    character(20)::method
    allocate(model,source=estimator);call model%bridge_reset()
    if(present(stored))then
      train%sparse=sparse_rows(stored,fold%train);test%sparse=sparse_rows(stored,fold%test)
    else
      train%dense=x(fold%train,:);test%dense=x(fold%test,:)
    endif
    if(present(sample_weight))fit_weight=sample_weight(fold%train)
    if(present(cv_sample_weight))score_weight=cv_sample_weight(fold%test)
    classifier=model%bridge_kind()==1
    if(present(ym))then
      truth=ym(fold%test,:)
      if(classifier)then
        call require(model%bridge_supports('fit_classification_matrix'),'SFS composition has no matrix classification fit bridge')
        labels=classifier_integer_labels(ym(fold%train,:))
        call model%bridge_fit_classification_matrix(train,labels,fit_weight)
      else
        call model%bridge_fit_regression(train,ym(fold%train,:),.false.,fit_weight)
      endif
    else if(present(yi))then
      truth=reshape(real(yi(fold%test),dp),[size(fold%test),1])
      call model%bridge_fit_classification(train,yi(fold%train),fit_weight)
    else
      truth=reshape(yr(fold%test),[size(fold%test),1])
      call model%bridge_fit_regression(train,reshape(yr(fold%train),[size(fold%train),1]),.true.,fit_weight)
    endif
    if(present(ym))then
      if(associated(self%matrix_score_function))then
        score=self%matrix_score_function(model,truth,test%dense,test%sparse,score_weight);return
      endif
    else
      if(associated(self%weighted_score_function))then
        if(classifier)then
          score=self%weighted_score_function(model,test%dense,test%sparse,yi=int(truth(:,1)),sample_weight=score_weight)
        else
          score=self%weighted_score_function(model,test%dense,test%sparse,yr=truth(:,1),sample_weight=score_weight)
        endif
        return
      else if(associated(self%score_function))then
        if(classifier)then
          score=self%score_function(model,test%dense,test%sparse,yi=int(truth(:,1)))
        else
          score=self%score_function(model,test%dense,test%sparse,yr=truth(:,1))
        endif
        return
      endif
    endif
    ! Frozen estimators retain their original fitted width. Source scorers
    ! convert prediction-width errors into NaN folds; callbacks above own
    ! their input contract and must still run on the original subset.
    if(model%bridge_features()>0)then
      if(model%bridge_features()/=test%n_cols())then
        score=ieee_value(0._dp,ieee_quiet_nan);return
      endif
    endif
    if(self%scoring=='auto')then
      score=model%bridge_score_mutable(test,truth,score_weight,.not.present(ym));return
    endif
    if(classifier.and.is_classifier_response_scorer(self%scoring))then
      metadata=model%bridge_metadata()
      decision=any(self%scoring==[character(24)::'roc_auc','average_precision','top_k_accuracy']).and.model%bridge_supports('decision_function')
      method='predict_proba';if(decision)method='decision_function'
      call require(model%bridge_supports(trim(method)),'SFS composed scorer response method is unavailable')
      response=model%bridge_response_mutable(test,trim(method))
      score=classifier_response_values_score(self%scoring,int(truth),metadata,response,decision,score_weight)
      return
    endif
    response=model%bridge_response_mutable(test,'predict')
    call require(allocated(response%values),'SFS composed prediction must be an array')
    if(is_clustering_scorer(self%scoring))then
      score=ieee_value(0._dp,ieee_quiet_nan)
      if(present(ym).or.allocated(score_weight))return
      call require(size(response%values,2)==1,'clustering scorer requires rank-one predictions')
      score=named_clustering_score(self%scoring,truth(:,1),response%values(:,1));return
    endif
    if(is_regression_scorer(self%scoring))then
      if(present(ym))then
        score=named_regression_matrix_score(self%scoring,truth,response%values,score_weight)
      else
        score=named_regression_score(self%scoring,truth(:,1),response%values(:,1),score_weight)
      endif
    else
      call require(classifier,'SFS composed regressor requires a regression scorer')
      if(present(ym))then
        score=named_matrix_label_score(self%scoring,int(truth),int(response%values),score_weight)
      else
        score=named_label_score(self%scoring,int(truth(:,1)),int(response%values(:,1)),score_weight)
      endif
    endif
  end function
  recursive real(dp)function fold_matrix_score(self,estimator,fold,y,classifier,x,stored,sample_weight,cv_sample_weight)result(score)
    class(sequential_feature_selector),intent(in)::self
    class(*),intent(in)::estimator
    type(index_split),intent(in)::fold
    real(dp),intent(in)::y(:,:)
    logical,intent(in)::classifier
    real(dp),optional,intent(in)::x(:,:)
    type(csr_matrix),optional,intent(in)::stored
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    real(dp),allocatable::fit_weight(:),score_weight(:)
    class(*),allocatable::model
    type(csr_matrix)::train,test
    select type(estimator)
    class is(dense_transformer)
      score=fold_composed_score(self,estimator,fold,x,stored,ym=y,sample_weight=sample_weight,cv_sample_weight=cv_sample_weight)
      return
    end select
    allocate(model,source=estimator)
    if(present(sample_weight))fit_weight=sample_weight(fold%train)
    if(present(cv_sample_weight))score_weight=cv_sample_weight(fold%test)
    call recursive_reset(model);call reset_matrix_regressor_clone(model)
    if(present(stored))then
      train=sparse_rows(stored,fold%train);test=sparse_rows(stored,fold%test)
      if(classifier)then
        call fit_matrix_classifier(model,train,y(fold%train,:),fit_weight)
      else
        call fit_matrix_regressor(model,train,y(fold%train,:),fit_weight)
      endif
      if(is_clustering_scorer(self%scoring).and..not.associated(self%matrix_score_function))then
        score=ieee_value(0._dp,ieee_quiet_nan)
      else
        score=recursive_matrix_cv_score(model,self%scoring,self%matrix_score_function,y(fold%test,:),stored=test,sample_weight=score_weight)
      endif
    else
      if(classifier)then
        call fit_matrix_classifier(model,x(fold%train,:),y(fold%train,:),fit_weight)
      else
        call fit_matrix_regressor(model,x(fold%train,:),y(fold%train,:),fit_weight)
      endif
      if(is_clustering_scorer(self%scoring).and..not.associated(self%matrix_score_function))then
        score=ieee_value(0._dp,ieee_quiet_nan)
      else
        score=recursive_matrix_cv_score(model,self%scoring,self%matrix_score_function,y(fold%test,:),x=x(fold%test,:),sample_weight=score_weight)
      endif
    endif
  end function
  recursive real(dp)function fold_score(self,estimator,fold,x,stored,yr,yi,sample_weight,cv_sample_weight)result(score)
    class(sequential_feature_selector),intent(in)::self
    class(*),intent(in)::estimator
    type(index_split),intent(in)::fold
    real(dp),optional,intent(in)::x(:,:),yr(:)
    integer,optional,intent(in)::yi(:)
    type(csr_matrix),optional,intent(in)::stored
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    real(dp),allocatable::fit_weight(:),score_weight(:),target(:)
    integer,allocatable::class_target(:)
    class(*),allocatable::model
    type(csr_matrix)::train,test
    select type(estimator)
    class is(dense_transformer)
      score=fold_composed_score(self,estimator,fold,x,stored,yr=yr,yi=yi,sample_weight=sample_weight,cv_sample_weight=cv_sample_weight)
      return
    end select
    allocate(model,source=estimator)
    call reset_sgd_fit(model);call reset_mlp_fit(model);call reset_boosting_fit(model);call reset_svm_regression_clone(model)
    select type(model)
    type is(svc);call reset_svc_fit(model)
    type is(nu_svc);call reset_nu_svc_fit(model)
    end select
    if(present(sample_weight).or.present(cv_sample_weight).or.associated(self%weighted_score_function).or.recursive_adapter_needed(model))then
      call recursive_reset(model)
      if(present(sample_weight))fit_weight=sample_weight(fold%train)
      if(present(cv_sample_weight))score_weight=cv_sample_weight(fold%test)
      if(present(yr))target=yr(fold%train)
      if(present(yi))class_target=yi(fold%train)
      if(present(stored))then
        train=sparse_rows(stored,fold%train);test=sparse_rows(stored,fold%test)
        call recursive_train(model,stored=train,yr=target,yi=class_target,sample_weight=fit_weight)
        if(present(yr))target=yr(fold%test)
        if(present(yi))class_target=yi(fold%test)
        if(associated(self%score_function))then
          score=evaluate(self,model,stored=test,yr=target,yi=class_target)
        else if(self%scoring=='auto'.and..not.associated(self%weighted_score_function))then
          score=recursive_score(model,stored=test,yr=target,yi=class_target,sample_weight=score_weight)
        else
          if(is_clustering_scorer(self%scoring).and.allocated(score_weight).and..not.associated(self%weighted_score_function))then
            score=ieee_value(0._dp,ieee_quiet_nan)
          else
            score=recursive_cv_score(model,self%scoring,self%weighted_score_function,stored=test,yr=target,yi=class_target,sample_weight=score_weight)
          endif
        endif
      else
        call recursive_train(model,x=x(fold%train,:),yr=target,yi=class_target,sample_weight=fit_weight)
        if(present(yr))target=yr(fold%test)
        if(present(yi))class_target=yi(fold%test)
        if(associated(self%score_function))then
          score=evaluate(self,model,x=x(fold%test,:),yr=target,yi=class_target)
        else if(self%scoring=='auto'.and..not.associated(self%weighted_score_function))then
          score=recursive_score(model,x=x(fold%test,:),yr=target,yi=class_target,sample_weight=score_weight)
        else
          if(is_clustering_scorer(self%scoring).and.allocated(score_weight).and..not.associated(self%weighted_score_function))then
            score=ieee_value(0._dp,ieee_quiet_nan)
          else
            score=recursive_cv_score(model,self%scoring,self%weighted_score_function,x=x(fold%test,:),yr=target,yi=class_target,sample_weight=score_weight)
          endif
        endif
      endif
      return
    endif
    if(present(stored))then
      train=sparse_rows(stored,fold%train);test=sparse_rows(stored,fold%test)
      if(present(yi))then
        select type(model)
        class is(ridge_classifier);call model%fit(train,yi(fold%train))
        class default;call sparse_train_classifier(model,train,yi(fold%train))
        end select
        score=evaluate(self,model,stored=test,yi=yi(fold%test))
      else
        call sparse_train_regressor(model,train,yr(fold%train))
        score=evaluate(self,model,stored=test,yr=yr(fold%test))
      endif
    else if(present(yi))then
      call train_classifier(model,x(fold%train,:),yi(fold%train))
      score=evaluate(self,model,x=x(fold%test,:),yi=yi(fold%test))
    else
      call train_regressor(model,x(fold%train,:),yr(fold%train))
      score=evaluate(self,model,x=x(fold%test,:),yr=yr(fold%test))
    endif
  end function
  real(dp)function evaluate(self,model,x,stored,yr,yi)result(value)
    class(sequential_feature_selector),intent(in)::self
    class(*),intent(in)::model
    real(dp),optional,intent(in)::x(:,:),yr(:)
    integer,optional,intent(in)::yi(:)
    type(csr_matrix),optional,intent(in)::stored
    real(dp),allocatable::prediction(:),prob(:,:),response(:,:)
    integer,allocatable::predicted(:),classes(:)
    integer::positive
    character(8)::method,average
    if(associated(self%score_function))then
      value=self%score_function(model,x,stored,yr,yi);return
    endif
    if(present(yr))then
      if(self%scoring=='auto')then
        select type(model)
        class is(tweedie_regressor)
          if(present(stored))then
            value=model%score(stored,yr)
          else
            value=model%score(x,yr)
          endif
          return
        end select
      endif
      if(present(stored))then
        prediction=sparse_regression(model,stored)
      else
        prediction=regression(model,x)
      endif
      if(self%scoring=='auto')then
        value=r2_score(yr,prediction)
      else if(is_clustering_scorer(self%scoring))then
        value=named_clustering_score(self%scoring,yr,prediction)
      else
        call require(is_regression_scorer(self%scoring),'regressor requires a prediction regression scorer')
        value=named_regression_score(self%scoring,yr,prediction)
      endif
      return
    endif
    if(present(stored))then
      select type(model)
      class is(ridge_classifier);predicted=model%predict(stored)
      class default;predicted=sparse_labels(model,stored)
      end select
    else
      predicted=labels(model,x)
    endif
    if(self%scoring=='auto')then
      value=accuracy_score(yi,predicted);return
    endif
    if(is_regression_scorer(self%scoring))then
      value=named_regression_score(self%scoring,real(yi,dp),real(predicted,dp));return
    endif
    select case(self%scoring)
    case('neg_log_loss','roc_auc','average_precision','neg_brier_score','roc_auc_ovo', &
      'roc_auc_ovo_weighted','roc_auc_ovr','roc_auc_ovr_weighted','top_k_accuracy')
      classes=base_classes(model);positive=classes(size(classes))
      if(self%scoring=='average_precision')then
        positive=1;call require(any(classes==1),'average_precision requires fitted positive label 1')
      endif
      if(self%scoring=='roc_auc'.or.self%scoring=='average_precision'.or.self%scoring=='top_k_accuracy')then
        if(self%scoring=='roc_auc')call require(size(classes)<=2,'roc_auc requires binary fitted classes')
        if(base_decision(model))then
          if(present(stored))then
            select type(model)
            class is(ridge_classifier);response=model%decision_function(stored)
            class default;response=sparse_decisions(model,stored)
            end select
          else
            response=decisions(model,x)
          endif
          if(size(classes)==2.and.positive==classes(1))response=-response
        else
          prob=probability(model,x,stored)
          if(size(classes)<=2)then
            call require(size(prob,2)>=2,'binary response requires two probability columns')
            response=prob(:,label_index(classes,positive):label_index(classes,positive))
          else
            response=prob
          endif
        endif
        if(self%scoring=='top_k_accuracy')then
          if(size(classes)<=2)then
            value=top_k_accuracy_score(yi,response(:,1))
          else
            value=top_k_accuracy_score(yi,response)
          endif
        else if(self%scoring=='roc_auc')then
          value=roc_auc_score(yi,response(:,1))
        else if(size(classes)<=2)then
          value=average_precision_score(yi,response(:,1),pos_label=positive)
        else
          value=average_precision_score(yi,response,pos_label=positive)
        endif
      else
        prob=probability(model,x,stored)
        if(size(classes)<=2)call require(size(prob,2)>=2,'binary response requires two probability columns')
        if(index(self%scoring,'roc_auc_')==1)then
          method='ovr';if(index(self%scoring,'ovo')>0)method='ovo'
          average='macro';if(index(self%scoring,'weighted')>0)average='weighted'
          if(size(classes)<=2)then
            value=roc_auc_score(yi,prob(:,size(classes)))
          else
            value=roc_auc_score(yi,prob,average=trim(average),multi_class=trim(method))
          endif
        else if(self%scoring=='neg_brier_score')then
          call require(size(classes)<=2,'neg_brier_score requires binary classification')
          value=-brier_score_loss(yi,prob(:,size(classes)))
        else if(size(classes)<=2)then
          value=-log_loss(yi,prob(:,size(classes)))
        else
          value=-log_loss(yi,prob)
        endif
      endif
    case default
      value=named_label_score(self%scoring,yi,predicted)
    end select
  end function
  function probability(model,x,stored)result(prob)
    class(*),intent(in)::model
    real(dp),optional,intent(in)::x(:,:)
    type(csr_matrix),optional,intent(in)::stored
    real(dp),allocatable::prob(:,:)
    call require(base_proba(model),'SequentialFeatureSelector scorer requires predict_proba')
    if(present(stored))then
      prob=sparse_probabilities(model,stored)
    else
      prob=probabilities(model,x)
    endif
  end function
  function support_mask(self)result(mask)
    class(sequential_feature_selector),intent(in)::self
    logical,allocatable::mask(:)
    call require(allocated(self%support_),'SequentialFeatureSelector is not fitted');mask=self%support_
  end function
  function support_indices(self)result(ids)
    class(sequential_feature_selector),intent(in)::self
    integer,allocatable::ids(:)
    integer::i
    call require(allocated(self%support_),'SequentialFeatureSelector is not fitted')
    ids=pack([(i,i=1,size(self%support_))],self%support_)
  end function
  function feature_names(self,input_features)result(names)
    class(sequential_feature_selector),intent(in)::self
    character(*),optional,intent(in)::input_features(:)
    type(feature_string),allocatable::names(:)
    integer,allocatable::ids(:)
    integer::i
    character(32)::buffer
    ids=self%get_support_indices();allocate(names(size(ids)))
    if(present(input_features))then
      call require(size(input_features)==self%n_features_in_,'SequentialFeatureSelector feature name count mismatch')
      do i=1,size(ids);names(i)%text=trim(input_features(ids(i)));enddo
    else
      do i=1,size(ids)
        write(buffer,'(a,i0)')'x',ids(i)-1;names(i)%text=trim(buffer)
      enddo
    endif
  end function
  function transform_dense(self,x)result(z)
    class(sequential_feature_selector),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::z(:,:)
    integer,allocatable::ids(:)
    ids=self%get_support_indices()
    call require(size(x,1)>0.and.size(x,2)==self%n_features_in_,'SequentialFeatureSelector feature count mismatch')
    call values_valid(reshape(x,[size(x)]),transform_allows_nan(self));z=x(:,ids)
  end function
  function transform_csr(self,x)result(z)
    class(sequential_feature_selector),intent(in)::self
    type(csr_matrix),intent(in)::x
    type(csr_matrix)::z,active
    integer,allocatable::ids(:)
    ids=self%get_support_indices();active=csr_active_prefix(x)
    call require(x%n_rows>0.and.x%n_cols==self%n_features_in_,'SequentialFeatureSelector feature count mismatch')
    call values_valid(active%data,transform_allows_nan(self));z=csr_columns(active,ids)
  end function
  function transform_csc(self,x)result(z)
    class(sequential_feature_selector),intent(in)::self
    type(csc_matrix),intent(in)::x
    type(csr_matrix)::z
    z=self%transform(csr_from_csc(x))
  end function
  function inverse_dense(self,x)result(z)
    class(sequential_feature_selector),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::z(:,:)
    integer,allocatable::ids(:)
    ids=self%get_support_indices()
    call require(size(x,1)>0.and.size(x,2)>0.and.size(x,2)==size(ids),'SequentialFeatureSelector inverse feature count mismatch')
    call values_valid(reshape(x,[size(x)]),.false.)
    allocate(z(size(x,1),self%n_features_in_));z=0;z(:,ids)=x
  end function
  function inverse_csr(self,x)result(z)
    class(sequential_feature_selector),intent(in)::self
    type(csr_matrix),intent(in)::x
    type(csc_matrix)::z
    z=self%inverse_transform(csc_from_csr(x))
  end function
  function inverse_csc(self,x)result(z)
    class(sequential_feature_selector),intent(in)::self
    type(csc_matrix),intent(in)::x
    type(csc_matrix)::z
    integer,allocatable::ids(:),counts(:)
    integer::i
    ids=self%get_support_indices();call x%validate()
    call require(x%n_cols>0.and.x%n_cols==size(ids),'SequentialFeatureSelector inverse feature count mismatch')
    allocate(counts(self%n_features_in_));counts=0;counts(ids)=x%indptr(2:)-x%indptr(:x%n_cols)
    z%n_rows=x%n_rows;z%n_cols=self%n_features_in_
    allocate(z%indptr(z%n_cols+1));z%indptr(1)=1
    do i=1,z%n_cols;z%indptr(i+1)=z%indptr(i)+counts(i);enddo
    z%data=x%data(:x%nnz());z%indices=x%indices(:x%nnz())
  end function
  recursive subroutine fit_dense_real(self,x,y,estimator,sample_weight,cv_sample_weight)
    class(sequential_feature_selector),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:)
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    class(*),allocatable::configured
    call configured_estimator(self,estimator,configured)
    call fit_core(self,configured,size(x,1),size(x,2),x=x,yr=y,sample_weight=sample_weight,cv_sample_weight=cv_sample_weight)
  end subroutine
  recursive function ft_dense_real(self,x,y,estimator,sample_weight,cv_sample_weight)result(z)
    class(sequential_feature_selector),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:)
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    real(dp),allocatable::z(:,:)
    call self%fit(x,y,estimator,sample_weight,cv_sample_weight);z=self%transform(x)
  end function
  recursive subroutine fit_dense_integer(self,x,y,estimator,sample_weight,cv_sample_weight)
    class(sequential_feature_selector),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:)
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    class(*),allocatable::configured
    call configured_estimator(self,estimator,configured)
    if(recursive_supported(configured,.true.))then
      call fit_core(self,configured,size(x,1),size(x,2),x=x,yi=y,sample_weight=sample_weight,cv_sample_weight=cv_sample_weight)
    else
      call fit_core(self,configured,size(x,1),size(x,2),x=x,yr=real(y,dp),sample_weight=sample_weight,cv_sample_weight=cv_sample_weight)
    endif
  end subroutine
  recursive function ft_dense_integer(self,x,y,estimator,sample_weight,cv_sample_weight)result(z)
    class(sequential_feature_selector),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:)
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    real(dp),allocatable::z(:,:)
    call self%fit(x,y,estimator,sample_weight,cv_sample_weight);z=self%transform(x)
  end function
  recursive subroutine fit_csr_real(self,x,y,estimator,sample_weight,cv_sample_weight)
    class(sequential_feature_selector),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    class(*),allocatable::configured
    call configured_estimator(self,estimator,configured)
    call fit_core(self,configured,x%n_rows,x%n_cols,stored=csr_active_prefix(x),yr=y,sample_weight=sample_weight,cv_sample_weight=cv_sample_weight)
  end subroutine
  recursive function ft_csr_real(self,x,y,estimator,sample_weight,cv_sample_weight)result(z)
    class(sequential_feature_selector),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    type(csr_matrix)::z
    call self%fit(x,y,estimator,sample_weight,cv_sample_weight);z=self%transform(x)
  end function
  recursive subroutine fit_csr_integer(self,x,y,estimator,sample_weight,cv_sample_weight)
    class(sequential_feature_selector),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    class(*),allocatable::configured
    call configured_estimator(self,estimator,configured)
    if(recursive_supported(configured,.true.))then
      call fit_core(self,configured,x%n_rows,x%n_cols,stored=csr_active_prefix(x),yi=y,sample_weight=sample_weight,cv_sample_weight=cv_sample_weight)
    else
      call fit_core(self,configured,x%n_rows,x%n_cols,stored=csr_active_prefix(x),yr=real(y,dp),sample_weight=sample_weight,cv_sample_weight=cv_sample_weight)
    endif
  end subroutine
  recursive function ft_csr_integer(self,x,y,estimator,sample_weight,cv_sample_weight)result(z)
    class(sequential_feature_selector),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    type(csr_matrix)::z
    call self%fit(x,y,estimator,sample_weight,cv_sample_weight);z=self%transform(x)
  end function
  recursive subroutine fit_csc_real(self,x,y,estimator,sample_weight,cv_sample_weight)
    class(sequential_feature_selector),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    class(*),allocatable::configured
    call configured_estimator(self,estimator,configured)
    call fit_core(self,configured,x%n_rows,x%n_cols,stored=csr_from_csc(x),yr=y,sample_weight=sample_weight,cv_sample_weight=cv_sample_weight)
  end subroutine
  recursive function ft_csc_real(self,x,y,estimator,sample_weight,cv_sample_weight)result(z)
    class(sequential_feature_selector),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    type(csr_matrix)::z
    call self%fit(x,y,estimator,sample_weight,cv_sample_weight);z=self%transform(x)
  end function
  recursive subroutine fit_csc_integer(self,x,y,estimator,sample_weight,cv_sample_weight)
    class(sequential_feature_selector),intent(inout)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:)
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    class(*),allocatable::configured
    call configured_estimator(self,estimator,configured)
    if(recursive_supported(configured,.true.))then
      call fit_core(self,configured,x%n_rows,x%n_cols,stored=csr_from_csc(x),yi=y,sample_weight=sample_weight,cv_sample_weight=cv_sample_weight)
    else
      call fit_core(self,configured,x%n_rows,x%n_cols,stored=csr_from_csc(x),yr=real(y,dp),sample_weight=sample_weight,cv_sample_weight=cv_sample_weight)
    endif
  end subroutine
  recursive function ft_csc_integer(self,x,y,estimator,sample_weight,cv_sample_weight)result(z)
    class(sequential_feature_selector),intent(inout)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:)
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    type(csr_matrix)::z
    call self%fit(x,y,estimator,sample_weight,cv_sample_weight);z=self%transform(x)
  end function
  recursive subroutine fit_matrix_dense(self,x,y,estimator,sample_weight,cv_sample_weight)
    class(sequential_feature_selector),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:,:)
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    class(*),allocatable::configured
    call configured_estimator(self,estimator,configured)
    call fit_core(self,configured,size(x,1),size(x,2),x=x,ym=y,sample_weight=sample_weight,cv_sample_weight=cv_sample_weight)
  end subroutine
  recursive function ft_matrix_dense(self,x,y,estimator,sample_weight,cv_sample_weight)result(z)
    class(sequential_feature_selector),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:,:)
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    real(dp),allocatable::z(:,:)
    call self%fit(x,y,estimator,sample_weight,cv_sample_weight);z=self%transform(x)
  end function
  recursive subroutine fit_im_dense(self,x,y,estimator,sample_weight,cv_sample_weight)
    class(sequential_feature_selector),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:,:)
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    class(*),allocatable::configured
    call configured_estimator(self,estimator,configured)
    call fit_core(self,configured,size(x,1),size(x,2),x=x,ym=real(y,dp),sample_weight=sample_weight,cv_sample_weight=cv_sample_weight)
  end subroutine
  recursive function ft_im_dense(self,x,y,estimator,sample_weight,cv_sample_weight)result(z)
    class(sequential_feature_selector),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:,:)
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    real(dp),allocatable::z(:,:)
    call self%fit(x,y,estimator,sample_weight,cv_sample_weight);z=self%transform(x)
  end function
  recursive subroutine fit_matrix_csr(self,x,y,estimator,sample_weight,cv_sample_weight)
    class(sequential_feature_selector),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    class(*),allocatable::configured
    call configured_estimator(self,estimator,configured)
    call fit_core(self,configured,x%n_rows,x%n_cols,stored=csr_active_prefix(x),ym=y,sample_weight=sample_weight,cv_sample_weight=cv_sample_weight)
  end subroutine
  recursive function ft_matrix_csr(self,x,y,estimator,sample_weight,cv_sample_weight)result(z)
    class(sequential_feature_selector),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    type(csr_matrix)::z
    call self%fit(x,y,estimator,sample_weight,cv_sample_weight);z=self%transform(x)
  end function
  recursive subroutine fit_im_csr(self,x,y,estimator,sample_weight,cv_sample_weight)
    class(sequential_feature_selector),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    class(*),allocatable::configured
    call configured_estimator(self,estimator,configured)
    call fit_core(self,configured,x%n_rows,x%n_cols,stored=csr_active_prefix(x),ym=real(y,dp),sample_weight=sample_weight,cv_sample_weight=cv_sample_weight)
  end subroutine
  recursive function ft_im_csr(self,x,y,estimator,sample_weight,cv_sample_weight)result(z)
    class(sequential_feature_selector),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    type(csr_matrix)::z
    call self%fit(x,y,estimator,sample_weight,cv_sample_weight);z=self%transform(x)
  end function
  recursive subroutine fit_matrix_csc(self,x,y,estimator,sample_weight,cv_sample_weight)
    class(sequential_feature_selector),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    class(*),allocatable::configured
    call configured_estimator(self,estimator,configured)
    call fit_core(self,configured,x%n_rows,x%n_cols,stored=csr_from_csc(x),ym=y,sample_weight=sample_weight,cv_sample_weight=cv_sample_weight)
  end subroutine
  recursive function ft_matrix_csc(self,x,y,estimator,sample_weight,cv_sample_weight)result(z)
    class(sequential_feature_selector),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    type(csr_matrix)::z
    call self%fit(x,y,estimator,sample_weight,cv_sample_weight);z=self%transform(x)
  end function
  recursive subroutine fit_im_csc(self,x,y,estimator,sample_weight,cv_sample_weight)
    class(sequential_feature_selector),intent(inout)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    class(*),allocatable::configured
    call configured_estimator(self,estimator,configured)
    call fit_core(self,configured,x%n_rows,x%n_cols,stored=csr_from_csc(x),ym=real(y,dp),sample_weight=sample_weight,cv_sample_weight=cv_sample_weight)
  end subroutine
  recursive function ft_im_csc(self,x,y,estimator,sample_weight,cv_sample_weight)result(z)
    class(sequential_feature_selector),intent(inout)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    type(csr_matrix)::z
    call self%fit(x,y,estimator,sample_weight,cv_sample_weight);z=self%transform(x)
  end function
  recursive subroutine fit_without_target_dense(self,x,estimator,sample_weight,cv_sample_weight)
    class(sequential_feature_selector),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    class(*),allocatable::configured
    call configured_estimator(self,estimator,configured)
    call fit_core(self,configured,size(x,1),size(x,2),x=x,sample_weight=sample_weight,cv_sample_weight=cv_sample_weight)
  end subroutine
  recursive function ft_without_target_dense(self,x,estimator,sample_weight,cv_sample_weight)result(z)
    class(sequential_feature_selector),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    real(dp),allocatable::z(:,:)
    call self%fit(x,estimator,sample_weight,cv_sample_weight);z=self%transform(x)
  end function
  recursive subroutine fit_without_target_csr(self,x,estimator,sample_weight,cv_sample_weight)
    class(sequential_feature_selector),intent(inout)::self
    type(csr_matrix),intent(in)::x
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    class(*),allocatable::configured
    call configured_estimator(self,estimator,configured)
    call fit_core(self,configured,x%n_rows,x%n_cols,stored=csr_active_prefix(x),sample_weight=sample_weight,cv_sample_weight=cv_sample_weight)
  end subroutine
  recursive function ft_without_target_csr(self,x,estimator,sample_weight,cv_sample_weight)result(z)
    class(sequential_feature_selector),intent(inout)::self
    type(csr_matrix),intent(in)::x
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    type(csr_matrix)::z
    call self%fit(x,estimator,sample_weight,cv_sample_weight);z=self%transform(x)
  end function
  recursive subroutine fit_without_target_csc(self,x,estimator,sample_weight,cv_sample_weight)
    class(sequential_feature_selector),intent(inout)::self
    type(csc_matrix),intent(in)::x
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    class(*),allocatable::configured
    call configured_estimator(self,estimator,configured)
    call fit_core(self,configured,x%n_rows,x%n_cols,stored=csr_from_csc(x),sample_weight=sample_weight,cv_sample_weight=cv_sample_weight)
  end subroutine
  recursive function ft_without_target_csc(self,x,estimator,sample_weight,cv_sample_weight)result(z)
    class(sequential_feature_selector),intent(inout)::self
    type(csc_matrix),intent(in)::x
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:),cv_sample_weight(:)
    type(csr_matrix)::z
    call self%fit(x,estimator,sample_weight,cv_sample_weight);z=self%transform(x)
  end function
end module
