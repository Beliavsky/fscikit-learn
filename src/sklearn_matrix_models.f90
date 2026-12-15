! Typed matrix-estimator adapters for sklearn model-selection contracts (BSD reference).
! Native storage, explicit base-estimator argument and registry are MIT integration.
module sklearn_matrix_models
 use sklearn_frozen,only:frozen_estimator
 use sklearn_bagging,only:bagging_classifier,bagging_regressor
 use sklearn_common,only:dp,require,unique_labels
 use sklearn_search_adapters,only:reset_search_clone,set_search_params
 use sklearn_parameter_space,only:parameter_set
 use sklearn_neighbor_graph,only:kneighbors_transformer,radius_neighbors_transformer
 use sklearn_pipeline,only:pipeline
 use sklearn_feature_composition,only:column_transformer,feature_union
 use sklearn_mds,only:mds
 use sklearn_spectral,only:spectral_embedding
 use sklearn_tsne,only:tsne
 use sklearn_decomposition,only:kernel_pca
 use sklearn_compose,only:transformed_target_regressor
 use sklearn_response_storage,only:matrix_prediction
 use sklearn_matrix_classification,only:matrix_classifier_supported
 use sklearn_base_dispatch,only:base_supported
 use sklearn_ridge_classification,only:ridge_classifier
 use sklearn_matrix_classification,only:fit_matrix_classifier,classifier_matrix_response
 use sklearn_matrix_regression,only:matrix_regressor_supported,predict_matrix_regressor
 use sklearn_recursive_selection,only:rfe
 use sklearn_recursive_composition,only:recursive_kind
 use sklearn_multioutput,only:multi_output_classifier,multi_output_regressor,classifier_chain,regressor_chain, &
  multioutput_probability,label_set
 use sklearn_neighbors,only:kneighbors_classifier,kneighbors_regressor,radius_neighbors_classifier, &
  radius_neighbors_regressor,neighbor_probability
 use sklearn_dummy,only:dummy_classifier,dummy_regressor,dummy_probability
 use sklearn_neural_network,only:mlp_classifier,mlp_regressor
 use sklearn_mlp_adapters,only:reset_mlp_fit,set_mlp_params
 use sklearn_metrics,only:accuracy_score
 use sklearn_multiclass,only:one_vs_rest_classifier
 use sklearn_linear_model,only:linear_regression,ridge,elastic_net
 use sklearn_svm,only:svr,nu_svr,linear_svr
 use sklearn_kernel_ridge,only:kernel_ridge
 use sklearn_gaussian_process,only:gaussian_process_regressor
 use sklearn_multitask,only:multi_task_elastic_net,multi_task_lasso,multi_task_elastic_net_cv,multi_task_lasso_cv
 use sklearn_tree,only:decision_tree_classifier,decision_tree_regressor,tree_probability
 use sklearn_ensemble,only:random_forest_classifier,random_forest_regressor
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_is_nan,ieee_value,ieee_quiet_nan,ieee_negative_inf
 implicit none
 private
 public::matrix_model_classifier,matrix_model_pairwise,matrix_model_fit,matrix_model_predict,matrix_model_score
 public::matrix_integer_labels,matrix_model_response,matrix_prediction,label_set,multioutput_probability
 public::matrix_model_check_scoring
 public::matrix_model_partial_reset,matrix_model_partial_fit,matrix_model_set_params
contains
 recursive subroutine matrix_model_set_params(model,parameters,base_estimator)
  class(*),intent(inout)::model
  type(parameter_set),intent(in)::parameters
  class(*),allocatable,optional,intent(inout)::base_estimator
  type(parameter_set)::child
  integer::i,separator,step
  logical::lasso_model,wrapper
  if(.not.allocated(parameters%items)) return
  if(size(parameters%items)==0)return
  if(size(parameters%items)>1) then
   allocate(child%items(1))
   do i=1,size(parameters%items)
    child%items(1)=parameters%items(i)
    call matrix_model_set_params(model,child,base_estimator)
   end do
   return
  end if
  call require(allocated(parameters%items(1)%name),'matrix parameter name is unallocated')
  select type(model)
  type is(column_transformer)
   call set_search_params(model,parameters);return
  type is(feature_union)
   call set_search_params(model,parameters);return
  class is(rfe)
   call set_search_params(model,parameters);return
  type is(transformed_target_regressor)
   separator=index(parameters%items(1)%name,'__')
   if(separator>1)then
    if(parameters%items(1)%name(:separator-1)=='regressor')then
     call require(allocated(model%regressor),'matrix target regressor is unallocated')
     child=parameters;child%items(1)%name=parameters%items(1)%name(separator+2:)
     call matrix_model_set_params(model%regressor,child);return
    end if
   end if
   call set_search_params(model,parameters);return
  type is(pipeline)
   do i=1,size(parameters%items)
    separator=index(parameters%items(i)%name,'__')
    call require(separator>1.and.separator+1<len(parameters%items(i)%name),'matrix Pipeline requires a nested parameter')
    step=model%named_step_index(parameters%items(i)%name(:separator-1))
    call require(step>0,'matrix Pipeline parameter names an unknown step')
    call require(model%steps(step)%action=='model','matrix Pipeline cannot parameterize passthrough')
    call require(allocated(model%steps(step)%model),'matrix Pipeline child is unallocated')
    child=parameters;child%items(1)%name=parameters%items(i)%name(separator+2:)
    call matrix_model_set_params(model%steps(step)%model,child)
   end do
   return
  end select
  if(size(parameters%items)==1) then
   separator=index(parameters%items(1)%name,'__')
   if(separator>0) then
    wrapper=.false.
    select type(model)
    type is(multi_output_classifier);wrapper=parameters%items(1)%name(:separator-1)=='estimator'
    type is(multi_output_regressor);wrapper=parameters%items(1)%name(:separator-1)=='estimator'
    type is(one_vs_rest_classifier);wrapper=parameters%items(1)%name(:separator-1)=='estimator'
    type is(classifier_chain);wrapper=parameters%items(1)%name(:separator-1)=='base_estimator'
    type is(regressor_chain);wrapper=parameters%items(1)%name(:separator-1)=='base_estimator'
    end select
    call require(wrapper,'unsupported matrix nested parameter name')
    call require(present(base_estimator),'nested matrix parameter requires a base estimator')
    call require(allocated(base_estimator),'nested matrix base estimator is unallocated')
    child=parameters;child%items(1)%name=parameters%items(1)%name(separator+2:)
    call matrix_model_set_params(base_estimator,child);return
   end if
  end if
  lasso_model=.false.
  select type(model)
  type is(multi_task_lasso_cv);lasso_model=.true.
  type is(multi_task_lasso);lasso_model=.true.
  end select
  select type(model)
  type is(mlp_classifier);call set_mlp_params(model,parameters)
  type is(mlp_regressor);call set_mlp_params(model,parameters)
  type is(radius_neighbors_classifier)
   do i=1,size(parameters%items)
    associate(item=>parameters%items(i))
     select case(item%name)
     case('radius');model%radius=item%value%as_real()
     case('weights');model%weights=item%value%as_text()
     case('metric');model%metric=item%value%as_text()
     case('p');model%p=item%value%as_real()
     case('outlier_label')
      select case(item%value%kind)
      case(5);model%outlier_mode='error'
      case(4)
       call require(item%value%as_text()=='most_frequent','invalid radius outlier mode')
       model%outlier_mode='most_frequent'
      case default
       model%outlier_mode='label';model%outlier_label=item%value%as_integer()
       if(allocated(model%outlier_labels)) deallocate(model%outlier_labels)
      end select
     case default;call require(.false.,'unsupported matrix radius_neighbors_classifier parameter')
     end select
    end associate
   end do
  type is(radius_neighbors_regressor)
   do i=1,size(parameters%items)
    associate(item=>parameters%items(i))
     select case(item%name)
     case('radius');model%radius=item%value%as_real()
     case('weights');model%weights=item%value%as_text()
     case('metric');model%metric=item%value%as_text()
     case('p');model%p=item%value%as_real()
     case default;call require(.false.,'unsupported matrix radius_neighbors_regressor parameter')
     end select
    end associate
   end do
  type is(dummy_classifier)
   do i=1,size(parameters%items)
    associate(item=>parameters%items(i))
     select case(item%name)
     case('strategy');model%strategy=item%value%as_text()
     case('random_state');model%random_state=item%value%as_integer()
     case('constant');model%constant=item%value%as_integer()
      if(allocated(model%constant_values)) deallocate(model%constant_values)
     case default;call require(.false.,'unsupported matrix dummy_classifier parameter')
     end select
    end associate
   end do
  type is(dummy_regressor)
   do i=1,size(parameters%items)
    associate(item=>parameters%items(i))
     select case(item%name)
     case('strategy');model%strategy=item%value%as_text()
     case('quantile');model%quantile=item%value%as_real()
     case('constant');model%constant=item%value%as_real()
      if(allocated(model%constant_values)) deallocate(model%constant_values)
     case default;call require(.false.,'unsupported matrix dummy_regressor parameter')
     end select
    end associate
   end do
  type is(kernel_ridge)
   call set_search_params(model,parameters)
  type is(gaussian_process_regressor)
   call set_search_params(model,parameters)
  class is(multi_task_elastic_net_cv)
   do i=1,size(parameters%items)
    associate(item=>parameters%items(i))
     select case(item%name)
     case('cv')
      model%cv=item%value%as_integer()
      if(allocated(model%splits))deallocate(model%splits)
      if(allocated(model%test_fold))deallocate(model%test_fold)
     case('alphas')
      if(allocated(model%alphas))deallocate(model%alphas)
      if(item%value%kind/=5)model%alphas=item%value%as_real_vector()
     case('n_alphas');model%n_alphas=item%value%as_integer()
     case('eps');model%eps=item%value%as_real()
     case('l1_ratio')
      call require(.not.lasso_model,'MultiTaskLassoCV does not expose l1_ratio')
      if(item%value%kind==6)then
       model%l1_ratios=item%value%as_real_vector()
      else
       model%l1_ratios=[item%value%as_real()]
      end if
     case('tol');model%tol=item%value%as_real()
     case('max_iter');model%max_iter=item%value%as_integer()
     case('fit_intercept');model%fit_intercept=item%value%as_logical()
     case('random_state');model%random_state=item%value%as_integer()
     case('selection');model%selection=item%value%as_text()
     case default;call require(.false.,'unsupported matrix multi-task CV parameter')
     end select
    end associate
   end do
  class is(multi_task_elastic_net)
   do i=1,size(parameters%items)
    associate(item=>parameters%items(i))
     select case(item%name)
     case('alpha');model%alpha=item%value%as_real()
     case('l1_ratio')
      call require(.not.lasso_model,'MultiTaskLasso does not expose l1_ratio')
      model%l1_ratio=item%value%as_real()
     case('tol');model%tol=item%value%as_real()
     case('max_iter');model%max_iter=item%value%as_integer()
     case('warm_start');model%warm_start=item%value%as_logical()
     case('fit_intercept');model%fit_intercept=item%value%as_logical()
     case('random_state');model%random_state=item%value%as_integer()
     case('selection');model%selection=item%value%as_text()
     case default;call require(.false.,'unsupported matrix multi-task parameter')
     end select
    end associate
   end do
  class default;call set_search_params(model,parameters)
  end select
 end subroutine
 subroutine matrix_model_partial_reset(model)
  class(*),intent(inout)::model
  call reset_search_clone(model);call reset_mlp_fit(model)
  select type(model)
  type is(multi_output_regressor);model=multi_output_regressor()
  type is(multi_output_classifier);model=multi_output_classifier()
  type is(one_vs_rest_classifier);model=one_vs_rest_classifier()
  end select
 end subroutine
 subroutine matrix_model_partial_fit(model,x,y,base_estimator,classes,weights)
  class(*),intent(inout)::model
  real(dp),intent(in)::x(:,:),y(:,:)
  class(*),optional,intent(in)::base_estimator
  integer,optional,intent(in)::classes(:)
  real(dp),optional,intent(in)::weights(:)
  class(*),allocatable::base
  integer,allocatable::labels(:,:)
  if(present(base_estimator)) then
   allocate(base,source=base_estimator);call reset_search_clone(base)
  end if
  select type(model)
  type is(mlp_classifier)
   call require(.not.present(weights),'MLP partial_fit does not accept sample_weight')
   labels=matrix_mlp_labels(y);call model%partial_fit(x,labels,classes)
  type is(mlp_regressor)
   call require(.not.present(weights),'MLP partial_fit does not accept sample_weight')
   call model%partial_fit(x,y)
  type is(multi_output_regressor)
   call require(allocated(base),'matrix incremental wrapper requires matrix_base_estimator')
   call model%partial_fit(x,y,base,weights)
  type is(multi_output_classifier)
   call require(.false.,'Source learning_curve supplies scalar classes instead of per-output class lists')
  type is(one_vs_rest_classifier)
   call require(allocated(base),'matrix incremental wrapper requires matrix_base_estimator')
   call require(size(y,2)==1,'Source incremental learning_curve OVR is not fitted with multilabel input')
   call require(.not.present(weights),'Source OVR partial_fit weights require metadata routing')
   labels=matrix_integer_labels(y);call model%partial_fit(x,labels(:,1),base,classes)
  class default;call require(.false.,'matrix estimator has no native partial_fit adapter')
  end select
 end subroutine
 subroutine matrix_model_check_scoring(model)
  class(*),intent(in)::model
  ! sklearn 1.6.1 check_scoring(None) fails while constructing metadata requests
  ! for these exact classes. Explicit named scoring and CV subclasses work.
  select type(model)
  type is(multi_task_elastic_net)
   call require(.false.,'Source MultiTaskElasticNet automatic CV scoring has invalid check_input metadata')
  type is(multi_task_lasso)
   call require(.false.,'Source MultiTaskLasso automatic CV scoring has invalid check_input metadata')
  end select
 end subroutine
 function matrix_mlp_labels(y) result(labels)
  real(dp),intent(in)::y(:,:)
  integer,allocatable::labels(:,:),classes(:)
  labels=matrix_integer_labels(y)
  if(size(y,2)>1) then
   classes=unique_labels(reshape(labels,[size(labels)]))
   call require(size(classes)<=2,'MLP does not accept multiclass-multioutput targets')
   labels=merge(1,0,labels/=0)
  end if
 end function
 function matrix_integer_labels(y) result(labels)
  real(dp),intent(in)::y(:,:)
  integer,allocatable::labels(:,:)
  call require(all(ieee_is_finite(y)),'matrix labels must be finite')
  call require(all(y>=-real(huge(1),dp)-1).and.all(y<=real(huge(1),dp)), &
   'matrix labels exceed default integer range')
  call require(all(y==anint(y)),'classification matrix labels must be integral')
  labels=int(y)
 end function
 logical function matrix_model_classifier(model) result(value)
  class(*),intent(in)::model
  value=.false.
  select type(model)
  type is(bagging_classifier);value=.true.
  type is(frozen_estimator);value=model%bridge_kind()==1
  type is(pipeline);value=model%bridge_kind()==1
  class is(rfe);value=recursive_kind(model)==1
  type is(mlp_classifier);value=.true.
  type is(kneighbors_classifier);value=.true.
  type is(radius_neighbors_classifier);value=.true.
  type is(dummy_classifier);value=.true.
  class is(ridge_classifier);value=.true.
  type is(multi_output_classifier);value=.true.
  type is(classifier_chain);value=.true.
  type is(one_vs_rest_classifier);value=.true.
  class is(decision_tree_classifier);value=.true.
  class is(random_forest_classifier);value=.true.
  end select
 end function
 recursive logical function matrix_model_pairwise(model) result(value)
  class(*),intent(in)::model
  value=.false.
  select type(model)
  type is(pipeline)
   if(allocated(model%steps))then
    if(size(model%steps)>0)then
     if(model%steps(1)%action=='model'.and.allocated(model%steps(1)%model)) &
      value=matrix_model_pairwise(model%steps(1)%model)
    end if
   end if
  type is(kneighbors_transformer);value=model%bridge_pairwise()
  type is(radius_neighbors_transformer);value=model%bridge_pairwise()
  type is(kernel_ridge);value=model%kernel=='precomputed'
  type is(kernel_pca);value=model%kernel=='precomputed'
  type is(mds);value=model%dissimilarity=='precomputed'
  type is(spectral_embedding);value=any(model%affinity==[character(32)::'precomputed','precomputed_nearest_neighbors'])
  type is(tsne);value=model%metric=='precomputed'
  type is(svr);value=model%kernel=='precomputed'
  type is(nu_svr);value=model%kernel=='precomputed'
  type is(kneighbors_classifier);value=model%metric=='precomputed'.and..not.allocated(model%metric_object)
  type is(kneighbors_regressor);value=model%metric=='precomputed'.and..not.allocated(model%metric_object)
  type is(radius_neighbors_classifier);value=model%metric=='precomputed'.and..not.allocated(model%metric_object)
  type is(radius_neighbors_regressor);value=model%metric=='precomputed'.and..not.allocated(model%metric_object)
  end select
 end function
 recursive logical function pipeline_matrix_tail_supported(model) result(ok)
  class(*),intent(in)::model
  integer::last
  ok=.false.
  select type(model)
  type is(transformed_target_regressor)
   ok=.true.
  type is(pipeline)
   if(.not.allocated(model%steps))return
   last=size(model%steps);if(last==0)return
   if(model%steps(last)%action/='model')return
   if(.not.allocated(model%steps(last)%model))return
   ok=pipeline_matrix_tail_supported(model%steps(last)%model)
  class default
   select type(model)
   class is(rfe);ok=recursive_kind(model)>0
   class default;ok=matrix_regressor_supported(model).or.matrix_classifier_supported(model).or.base_supported(model,.true.)
   end select
  end select
 end function
 subroutine matrix_model_fit(model,x,y,weights,base_estimator,reset_fit)
  class(*),intent(inout)::model
  real(dp),intent(in)::x(:,:),y(:,:)
  real(dp),optional,intent(in)::weights(:)
  class(*),optional,intent(in)::base_estimator
  logical,optional,intent(in)::reset_fit
  class(*),allocatable::base
  integer,allocatable::labels(:,:)
  logical::cold
  cold=.true.;if(present(reset_fit)) cold=reset_fit
  if(cold) then
   call reset_search_clone(model);call reset_mlp_fit(model)
  end if
  if(present(base_estimator)) then
   allocate(base,source=base_estimator);call reset_search_clone(base)
  end if
  if(matrix_model_classifier(model)) labels=matrix_integer_labels(y)
  select type(model)
  type is(bagging_classifier);call fit_matrix_classifier(model,x,y,weights)
  type is(bagging_regressor)
   call model%fit(x,y,sample_weight=weights)
  type is(transformed_target_regressor);call model%fit(x,y,weights)
  type is(pipeline)
   call require(pipeline_matrix_tail_supported(model),'matrix Pipeline model selection requires a registered estimator tail')
   call model%fit(x,y,weights)
  class is(rfe);call model%fit(x,y,sample_weight=weights)
  class is(ridge_classifier);call fit_matrix_classifier(model,x,y,weights)
  type is(multi_output_classifier)
   call require(allocated(base),'matrix CV wrapper requires matrix_base_estimator')
   call model%fit(x,labels,base,weights)
  type is(classifier_chain)
   call require(.not.present(weights),'classifier-chain CV fit weights require metadata routing, which is unbound')
   call require(allocated(base),'matrix CV wrapper requires matrix_base_estimator')
   call model%fit(x,labels,base,weights)
  type is(one_vs_rest_classifier)
   call require(.not.present(weights),'OVR CV fit weights require metadata routing, which is unbound')
   call require(allocated(base),'matrix CV wrapper requires matrix_base_estimator')
   call model%fit(x,labels,base,weights)
  type is(multi_output_regressor)
   call require(allocated(base),'matrix CV wrapper requires matrix_base_estimator')
   call model%fit(x,y,base,weights)
  type is(regressor_chain)
   call require(allocated(base),'matrix CV wrapper requires matrix_base_estimator')
   call model%fit(x,y,base,weights)
  type is(mlp_classifier)
   call require(.not.present(weights),'MLP fit does not accept sample_weight in Source 1.6.1')
   labels=matrix_mlp_labels(y);call model%fit(x,labels)
  type is(mlp_regressor)
   call require(.not.present(weights),'MLP fit does not accept sample_weight in Source 1.6.1')
   call model%fit(x,y)
  type is(kneighbors_classifier)
   call require(.not.present(weights),'KNeighborsClassifier fit does not accept sample_weight');call model%fit(x,labels)
  type is(radius_neighbors_classifier)
   call require(.not.present(weights),'RadiusNeighborsClassifier fit does not accept sample_weight');call model%fit(x,labels)
  type is(kneighbors_regressor)
   call require(.not.present(weights),'KNeighborsRegressor fit does not accept sample_weight');call model%fit(x,y)
  type is(radius_neighbors_regressor)
   call require(.not.present(weights),'RadiusNeighborsRegressor fit does not accept sample_weight');call model%fit(x,y)
  type is(dummy_classifier)
   if(model%strategy=='constant'.and.size(y,2)>1) &
    call require(allocated(model%constant_values),'Source multioutput dummy constant requires an output array')
   call model%fit(x,labels,weights)
  type is(dummy_regressor)
   if(model%strategy=='constant'.and.size(y,2)>1) &
    call require(allocated(model%constant_values),'Source multioutput dummy constant requires an output array')
   call model%fit(x,y,weights)
  type is(linear_regression);call model%fit(x,y,weights)
  type is(svr);call require(size(y,2)==1,'SVR matrix fit requires one response');call model%fit(x,y(:,1),weights)
  type is(nu_svr);call require(size(y,2)==1,'SVR matrix fit requires one response');call model%fit(x,y(:,1),weights)
  type is(linear_svr);call require(size(y,2)==1,'SVR matrix fit requires one response');call model%fit(x,y(:,1),weights)
  type is(ridge);call model%fit(x,y,weights)
  class is(elastic_net);call model%fit(x,y,weights)
  type is(kernel_ridge);call model%fit(x,y,weights)
  type is(gaussian_process_regressor)
   call require(.not.present(weights),'GPR fit does not accept sample_weight')
   call model%fit(x,y)
  class is(multi_task_elastic_net)
   call require(.not.present(weights),'multi-task fit does not accept sample_weight')
   if(cold) then
    if(allocated(model%coef_)) deallocate(model%coef_)
    if(allocated(model%intercept_)) deallocate(model%intercept_)
   end if
   call model%fit(x,y)
  class is(decision_tree_classifier);call model%fit(x,labels,weights)
  class is(decision_tree_regressor);call model%fit(x,y,weights)
  class is(random_forest_classifier);call model%fit(x,labels,weights)
  class is(random_forest_regressor);call model%fit(x,y,weights)
  class default;call require(.false.,'estimator has no native matrix fit adapter')
  end select
 end subroutine
 function matrix_model_predict(model,x) result(values)
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:)
  real(dp),allocatable::values(:,:)
  select type(model)
  type is(bagging_classifier);values=reshape(real(model%predict(x),dp),[size(x,1),1])
  type is(bagging_regressor);values=predict_matrix_regressor(model,x)
  type is(transformed_target_regressor);values=model%predict_matrix(x)
  type is(pipeline);values=model%predict_matrix(x)
  class is(rfe);values=model%predict_matrix(x)
  class is(ridge_classifier);values=real(model%predict_matrix(x),dp)
  type is(multi_output_regressor);values=model%predict(x)
  type is(regressor_chain);values=model%predict(x)
  type is(multi_output_classifier);values=real(model%predict(x),dp)
  type is(classifier_chain);values=real(model%predict(x),dp)
  type is(one_vs_rest_classifier)
   if(model%multilabel_) then
    values=real(model%predict_indicator(x),dp)
   else
    values=reshape(real(model%predict(x),dp),[size(x,1),1])
   end if
  type is(mlp_classifier)
   if(model%multilabel_) then
    values=real(model%predict_indicator(x),dp)
   else
    values=reshape(real(model%predict(x),dp),[size(x,1),1])
   end if
  type is(mlp_regressor);values=model%predict_multioutput(x)
  type is(kneighbors_classifier);values=real(model%predict_matrix(x),dp)
  type is(radius_neighbors_classifier);values=real(model%predict_matrix(x),dp)
  type is(kneighbors_regressor);values=model%predict_matrix(x)
  type is(radius_neighbors_regressor);values=model%predict_matrix(x)
  type is(dummy_classifier);values=real(model%predict_multi(x),dp)
  type is(dummy_regressor);values=model%predict_multi(x)
  type is(linear_regression);values=model%predict_matrix(x)
  type is(svr);values=predict_matrix_regressor(model,x)
  type is(nu_svr);values=predict_matrix_regressor(model,x)
  type is(linear_svr);values=predict_matrix_regressor(model,x)
  type is(ridge);values=model%predict_matrix(x)
  class is(elastic_net);values=model%predict_matrix(x)
  type is(kernel_ridge);values=model%predict_multi(x)
  type is(gaussian_process_regressor);values=model%predict_multi(x)
  class is(multi_task_elastic_net);values=model%predict(x)
  class is(decision_tree_classifier);values=real(model%predict_multi(x),dp)
  class is(decision_tree_regressor);values=model%predict_multi(x)
  class is(random_forest_classifier);values=real(model%predict_multi(x),dp)
  class is(random_forest_regressor);values=model%predict_multi(x)
  class default;call require(.false.,'estimator has no native matrix predict adapter')
  end select
 end function
 real(dp) function matrix_model_score(model,x,y) result(value)
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:),y(:,:)
  integer,allocatable::labels(:,:)
  value=0
  if(matrix_model_classifier(model)) labels=matrix_integer_labels(y)
  select type(model)
  type is(bagging_classifier)
   call require(size(y,2)==1,'BaggingClassifier requires one output');value=model%score(x,labels(:,1))
  type is(bagging_regressor)
   call require(size(y,2)==1,'BaggingRegressor matrix adapter requires one response');value=model%score(x,y(:,1))
  type is(transformed_target_regressor);value=model%score(x,y)
  type is(pipeline);value=model%score(x,y)
  class is(rfe);value=model%score(x,y)
  class is(ridge_classifier);value=model%score(x,labels)
  type is(multi_output_regressor);value=model%score(x,y)
  type is(regressor_chain);value=model%score(x,y)
  type is(multi_output_classifier);value=model%score(x,labels)
  type is(classifier_chain);value=model%score(x,labels)
  type is(one_vs_rest_classifier);value=model%score(x,labels)
  type is(mlp_classifier);value=accuracy_score(labels,matrix_integer_labels(matrix_model_predict(model,x)))
  type is(mlp_regressor);value=model%score(x,y)
  type is(kneighbors_classifier);value=model%score(x,labels)
  type is(radius_neighbors_classifier);value=model%score(x,labels)
  type is(kneighbors_regressor);value=model%score(x,y)
  type is(radius_neighbors_regressor);value=model%score(x,y)
  type is(dummy_classifier);value=model%score(x,labels)
  type is(dummy_regressor);value=model%score(x,y)
  type is(linear_regression);value=model%score(x,y)
  type is(svr);call require(size(y,2)==1,'SVR matrix score requires one response');value=model%score(x,y(:,1))
  type is(nu_svr);call require(size(y,2)==1,'SVR matrix score requires one response');value=model%score(x,y(:,1))
  type is(linear_svr);call require(size(y,2)==1,'SVR matrix score requires one response');value=model%score(x,y(:,1))
  type is(ridge);value=model%score(x,y)
  class is(elastic_net);value=model%score(x,y)
  type is(kernel_ridge);value=model%score(x,y)
  type is(gaussian_process_regressor);value=model%score(x,y)
  class is(multi_task_elastic_net);value=model%score(x,y)
  class is(decision_tree_classifier);value=model%score(x,labels)
  class is(decision_tree_regressor);value=model%score(x,y)
  class is(random_forest_classifier);value=model%score(x,labels)
  class is(random_forest_regressor);value=model%score(x,y)
  class default;call require(.false.,'estimator has no native matrix score adapter')
  end select
 end function
 subroutine quiet_log(values)
  real(dp),intent(inout)::values(:,:)
  integer::i,j
  do j=1,size(values,2)
   do i=1,size(values,1)
    if(ieee_is_nan(values(i,j))) then
     values(i,j)=ieee_value(0._dp,ieee_quiet_nan)
    else if(values(i,j)<0) then
     values(i,j)=ieee_value(0._dp,ieee_quiet_nan)
    else if(values(i,j)==0) then
     values(i,j)=ieee_value(0._dp,ieee_negative_inf)
    else
     values(i,j)=log(values(i,j))
    end if
   end do
  end do
 end subroutine
 recursive logical function predict_vector_shape(model,noutputs)result(vector)
  class(*),intent(in)::model
  integer,intent(in)::noutputs
  vector=.false.
  select type(model)
  type is(pipeline)
   if(allocated(model%steps))then
    if(size(model%steps)>0)then
     if(allocated(model%steps(size(model%steps))%model)) &
      vector=predict_vector_shape(model%steps(size(model%steps))%model,noutputs)
    end if
   end if
  type is(mlp_classifier);vector=.not.model%multilabel_
  type is(mlp_regressor);vector=model%n_outputs_==1
  type is(kneighbors_classifier);vector=.not.model%outputs_2d_
  type is(radius_neighbors_classifier);vector=.not.model%outputs_2d_
  type is(dummy_classifier);vector=model%n_outputs_==1
  type is(dummy_regressor);vector=model%n_outputs_==1
  type is(ridge);vector=noutputs==1
  type is(gaussian_process_regressor);vector=noutputs==1
  class is(rfe)
   if(allocated(model%estimator_))vector=predict_vector_shape(model%estimator_,noutputs)
  type is(one_vs_rest_classifier);vector=.not.model%multilabel_
  class is(decision_tree_classifier);vector=model%n_outputs_==1
  class is(decision_tree_regressor);vector=model%n_outputs_==1
  class is(random_forest_classifier);vector=model%n_outputs_==1
  class is(random_forest_regressor);vector=model%n_outputs_==1
  end select
 end function
 function matrix_model_response(model,x,method) result(result)
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:)
  character(*),intent(in)::method
  type(matrix_prediction)::result
  type(tree_probability),allocatable::prob(:)
  type(neighbor_probability),allocatable::neighbor_prob(:)
  type(dummy_probability),allocatable::dummy_prob(:)
  integer::j
  select type(model)
  type is(bagging_classifier);result=classifier_matrix_response(model,x,method);return
  class is(rfe)
   if(model%is_classifier_)then
    result=model%predict_response(x,method)
   else
    call require(method=='predict','RFE regressor has no requested classification response')
    result%values=model%predict_matrix(x)
    result%vector_response=predict_vector_shape(model,size(result%values,2))
   endif
   return
  type is(pipeline)
   if(matrix_model_classifier(model))then
    result=model%response_matrix(x,method);return
   end if
  class is(ridge_classifier)
   result=classifier_matrix_response(model,x,method);return
  end select
  ! Fitted labels belong to the response independently of the array/list shape.
  ! Chain array_classes below is a positional Source CV ordering adapter;
  ! classes retains the actual labels of every chain head.
  select type(model)
  type is(mlp_classifier)
   if(allocated(model%classes_)) result%array_classes=model%classes_
  type is(kneighbors_classifier)
   if(model%outputs_2d_) then
    if(allocated(model%classes_multi_)) result%classes=model%classes_multi_
   else
    if(allocated(model%classes_)) result%array_classes=model%classes_
   end if
  type is(radius_neighbors_classifier)
   if(model%outputs_2d_) then
    if(allocated(model%classes_multi_)) result%classes=model%classes_multi_
   else
    if(allocated(model%classes_)) result%array_classes=model%classes_
   end if
  type is(dummy_classifier)
   if(allocated(model%distributions_)) then
    if(model%n_outputs_==1) then
     result%array_classes=model%distributions_(1)%classes
    else
     allocate(result%classes(model%n_outputs_))
     do j=1,model%n_outputs_
      result%classes(j)%values=model%distributions_(j)%classes
     end do
    end if
   end if
  type is(multi_output_classifier)
   if(allocated(model%classes_)) result%classes=model%classes_
  type is(classifier_chain)
   if(allocated(model%classes_)) result%classes=model%classes_
  type is(one_vs_rest_classifier)
   if(allocated(model%classes_)) result%array_classes=model%classes_
  class is(decision_tree_classifier)
   if(model%n_outputs_==1) then
    if(allocated(model%classes_)) result%array_classes=model%classes_
   else
    if(allocated(model%classes_multi_)) result%classes=model%classes_multi_
   end if
  class is(random_forest_classifier)
   if(model%n_outputs_==1) then
    if(allocated(model%classes_)) result%array_classes=model%classes_
   else
    if(allocated(model%classes_multi_)) result%classes=model%classes_multi_
   end if
  end select
  if(method=='predict') then
   result%values=matrix_model_predict(model,x)
   result%vector_response=predict_vector_shape(model,size(result%values,2))
   return
  end if
  call require(matrix_model_classifier(model),'confidence response requires a classifier')
  select type(model)
  type is(mlp_classifier)
   call require(method=='predict_proba'.or.method=='predict_log_proba','MLPClassifier lacks requested response method')
   if(method=='predict_proba') then
    result%values=model%predict_proba(x)
   else
    result%values=model%predict_log_proba(x)
   end if
  type is(kneighbors_classifier)
   call require(method=='predict_proba','KNeighborsClassifier lacks requested response method')
   if(model%outputs_2d_) then
    neighbor_prob=model%predict_proba_multioutput(x)
   else
    result%values=model%predict_proba(x)
   end if
  type is(radius_neighbors_classifier)
   call require(method=='predict_proba','RadiusNeighborsClassifier lacks requested response method')
   if(model%outputs_2d_) then
    neighbor_prob=model%predict_proba_multioutput(x)
   else
    result%values=model%predict_proba(x)
   end if
  type is(dummy_classifier)
   call require(method=='predict_proba'.or.method=='predict_log_proba','DummyClassifier lacks requested response method')
   if(model%n_outputs_==1) then
    result%values=model%predict_proba(x)
    if(method=='predict_log_proba') call quiet_log(result%values)
   else
    dummy_prob=model%predict_proba_multi(x);allocate(result%outputs(size(dummy_prob)))
    do j=1,size(dummy_prob)
     result%outputs(j)%values=dummy_prob(j)%values
     result%outputs(j)%classes=model%distributions_(j)%classes
     if(method=='predict_log_proba') call quiet_log(result%outputs(j)%values)
    end do
   end if
  type is(multi_output_classifier)
   call require(method=='predict_proba','multioutput classifier exposes only predict_proba')
   result%outputs=model%predict_proba(x)
  type is(classifier_chain)
   select case(method)
   case('predict_proba');result%values=model%predict_proba(x)
   case('predict_log_proba');result%values=model%predict_proba(x);call quiet_log(result%values)
   case('decision_function');result%values=model%decision_function(x)
   case default;call require(.false.,'classifier chain lacks requested method')
   end select
   result%array_classes=[(j-1,j=1,size(model%classes_))]
  type is(one_vs_rest_classifier)
   select case(method)
   case('predict_proba');result%values=model%predict_proba(x)
   case('decision_function');result%values=model%decision_function(x)
    result%vector_response=size(model%estimators_)==1
   case default;call require(.false.,'OVR classifier lacks requested method')
   end select
   result%array_classes=model%classes_
  class is(decision_tree_classifier)
   call require(method=='predict_proba'.or.method=='predict_log_proba','tree lacks requested response method')
   if(model%n_outputs_==1) then
    result%values=model%predict_proba(x);result%array_classes=model%classes_
    if(method=='predict_log_proba') call quiet_log(result%values)
   else
    prob=model%predict_proba_multi(x);allocate(result%outputs(size(prob)))
    do j=1,size(prob)
     result%outputs(j)%values=prob(j)%values;result%outputs(j)%classes=model%classes_multi_(j)%values
     if(method=='predict_log_proba') call quiet_log(result%outputs(j)%values)
    end do
   end if
  class is(random_forest_classifier)
   call require(method=='predict_proba'.or.method=='predict_log_proba','forest lacks requested response method')
   if(model%n_outputs_==1) then
    result%values=model%predict_proba(x);result%array_classes=model%classes_
    if(method=='predict_log_proba') call quiet_log(result%values)
   else
    prob=model%predict_proba_multi(x);allocate(result%outputs(size(prob)))
    do j=1,size(prob)
     result%outputs(j)%values=prob(j)%values;result%outputs(j)%classes=model%classes_multi_(j)%values
     if(method=='predict_log_proba') call quiet_log(result%outputs(j)%values)
    end do
   end if
  end select
  if(allocated(neighbor_prob)) then
   allocate(result%outputs(size(neighbor_prob)))
   do j=1,size(neighbor_prob)
    result%outputs(j)%values=neighbor_prob(j)%values
    result%outputs(j)%classes=neighbor_prob(j)%classes
   end do
  end if
 end function
end module
