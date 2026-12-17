! Internal typed estimator adapters for sklearn-style parameter search (MIT).
module sklearn_search_adapters
  use sklearn_theil_search,only:reset_theil_fit,set_theil_parameter
  use sklearn_dummy_search,only:reset_dummy_fit,set_dummy_parameter
  use sklearn_covariance_bridge
  use sklearn_outlier_bridge,only:outlier_leaf,outlier_method_supported,outlier_supported,outlier_score_supported,fit_outlier_storage,outlier_response,reset_outlier,set_outlier_parameter
  use sklearn_embedding_composition,only:reset_embedding,set_embedding_parameter
  use sklearn_tree_embedding,only:random_trees_embedding
  use sklearn_frozen,only:frozen_estimator
  use sklearn_iterative_impute,only:iterative_imputer
  use sklearn_impute_search,only:reset_imputer_fit,set_imputer_parameter
  use sklearn_kernel_composition,only:reset_kernel_feature,set_kernel_feature_parameter
  use sklearn_manifold_composition,only:manifold_fit_supported,fit_manifold_storage,reset_manifold_fit,set_manifold_parameter
  use sklearn_gp_search,only:set_gp_parameter,set_gp_kernel_batch
  use sklearn_kmeans_search,only:kmeans_supported,reset_kmeans_fit,set_kmeans_parameter, &
    fit_kmeans_model,predict_kmeans_model,score_kmeans_model
  use sklearn_mixture,only:gaussian_mixture,bayesian_gaussian_mixture
  use sklearn_mixture_search,only:reset_mixture_fit,set_mixture_parameter
  use sklearn_decomposition_search,only:set_decomposition_parameter,reset_decomposition_fit
  use sklearn_feature_composition,only:column_transformer,feature_union,reset_composition_fit, &
    composition_supported=>supported,composition_fit=>fit_model,unsupervised_score_supported,model_unsupervised_score
  use sklearn_feature_storage,only:composition_matrix
  use sklearn_bagging,only:bagging_classifier,bagging_regressor,reset_bagging_fit,bagging_has_decision
  use sklearn_hist_gradient_boosting,only:hist_gradient_boosting_regressor,hist_gradient_boosting_classifier
  use sklearn_linear_model,only:passive_aggressive_regressor,passive_aggressive_classifier,perceptron
  use sklearn_quantile,only:quantile_regressor
  use sklearn_adaboost,only:adaboost_classifier
  use sklearn_adaboost_regression,only:adaboost_regressor
  use sklearn_classic_gradient_boosting,only:reset_boosting_fit
  use sklearn_common, only: dp,require,label_index,unique_labels
  use sklearn_parameter_space, only: parameter_set,parameter_value
  use sklearn_knn_search,only:set_knn_parameter
  use sklearn_radius_search,only:set_radius_parameter
  use sklearn_density_search,only:set_density_parameter
  use sklearn_spectral_cluster_search,only:set_spectral_cluster_parameter
  use sklearn_affinity_search,only:set_affinity_parameter
  use sklearn_mean_shift_search,only:set_mean_shift_parameter
  use sklearn_birch_search,only:set_birch_parameter
  use sklearn_agglomeration_search,only:set_agglomeration_parameter
  use sklearn_cluster,only:agglomerative_clustering,feature_agglomeration,birch,mean_shift,affinity_propagation,spectral_clustering
  use sklearn_hdbscan_search,only:set_hdbscan_parameter
  use sklearn_hdbscan,only:hdbscan
  use sklearn_optics_search,only:set_optics_parameter
  use sklearn_optics,only:optics
  use sklearn_dbscan_search,only:set_dbscan_parameter
  use sklearn_dbscan,only:dbscan
  use sklearn_density,only:kernel_density
  use sklearn_neighbor_graph_search,only:set_neighbor_graph_parameter
  use sklearn_base_dispatch, only: base_supported,train_classifier,train_regressor,labels,regression, &
    probabilities,decisions,base_classes,base_decision
  use sklearn_linear_model, only: ard_regression,bayesian_ridge,linear_regression,ridge,elastic_net,elastic_net_cv,lasso_cv,logistic_regression,tweedie_regressor,huber_regressor,ransac_regressor
  use sklearn_sgd, only: sgd_classifier,sgd_regressor
  use sklearn_sgd_clone, only: reset_sgd_fit
  use sklearn_naive_bayes, only: gaussian_nb,multinomial_nb
  use sklearn_neighbors, only: kneighbors_classifier,kneighbors_regressor,radius_neighbors_classifier,radius_neighbors_regressor
  use sklearn_tree, only: decision_tree_classifier,decision_tree_regressor,unlimited_tree_depth
  use sklearn_ensemble, only: random_forest_classifier,random_forest_regressor, &
    gradient_boosting_classifier,gradient_boosting_regressor,reset_forest_fit
  use sklearn_preprocessing, only: standard_scaler,minmax_scaler,robust_scaler
  use sklearn_mds,only:mds
 use sklearn_spectral,only:spectral_embedding
 use sklearn_tsne,only:tsne
  use sklearn_decomposition, only: pca,truncated_svd,kernel_pca
  use sklearn_feature_selection, only: select_k_best,variance_threshold,select_from_model
  use sklearn_sequential_selection,only:sequential_feature_selector,reset_sequential_fit
  use sklearn_recursive_selection,only:rfe,rfecv,reset_recursive_fit
  use sklearn_recursive_composition,only:recursive_kind,recursive_method,recursive_classes
 use sklearn_neighbor_graph,only:kneighbors_transformer,radius_neighbors_transformer
  use sklearn_pipeline, only: pipeline
  use sklearn_mlp_adapters,only:reset_mlp_fit,set_mlp_params
  use sklearn_neural_network,only:mlp_classifier,mlp_regressor
  use sklearn_matrix_regression,only:reset_matrix_regressor_clone
  use sklearn_ridge_classification,only:ridge_classifier,ridge_classifier_cv
  use sklearn_compose, only: transformed_target_regressor,reset_target_clone
  use sklearn_power_transform,only:power_transformer
  use sklearn_quantile_transform,only:quantile_transformer
  use sklearn_function_transformer,only:function_transformer
  use sklearn_nu_classification,only:reset_nu_svc_fit
  use sklearn_outlier,only:local_outlier_factor
  use sklearn_kernel_svm,only:one_class_svm
  use sklearn_svm, only: svc,linear_svc,nu_svc,reset_svc_fit,svr,nu_svr,linear_svr
  use sklearn_kernel_ridge,only:kernel_ridge
  use sklearn_gaussian_process,only:gaussian_process_regressor
  use sklearn_svm_clone,only:reset_svm_regression_clone
  use sklearn_weighted_linear, only: weighted_linear
  use sklearn_composite_scores, only: regression_score
  use sklearn_metrics, only: accuracy_score,roc_auc_score,average_precision_score,brier_score_loss,log_loss
  use sklearn_metrics,only:top_k_accuracy_score
  use sklearn_named_metrics,only:is_clustering_scorer,named_clustering_score,known_scorer,is_regression_scorer,named_regression_score,named_label_score
  use sklearn_ieee_math, only: ieee_mean,ieee_product,ieee_difference
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite
  implicit none
  private
  public :: search_pairwise,slice_search_x
  public :: search_classifier,set_search_params,fit_search_native,search_regression,search_labels
  public :: reset_search_clone,check_meta_x,check_meta_xy
  public :: search_probabilities,search_decisions,search_classes,native_search_score
  public :: native_scorer_score,clustering_scorer_score
contains
  ! Source input tags drive sample/Gram slicing; TTR does not forward pairwise.
  recursive logical function search_pairwise(model) result(pairwise)
    class(*),intent(in)::model
    pairwise=.false.
    select type(model)
    type is(spectral_clustering);pairwise=.not.associated(model%affinity_function).and.any(model%affinity==[character(32)::'precomputed','precomputed_nearest_neighbors'])
    type is(affinity_propagation);pairwise=model%affinity=='precomputed'
    type is(agglomerative_clustering);pairwise=model%metric=='precomputed'.and..not.associated(model%metric_function).and..not.associated(model%metric_matrix_function)
    type is(hdbscan);pairwise=model%metric=='precomputed'.and..not.associated(model%metric_function)
    type is(optics);pairwise=model%metric=='precomputed'.and..not.associated(model%metric_function)
    type is(dbscan);pairwise=model%metric=='precomputed'.and..not.associated(model%metric_function)
    type is(kneighbors_classifier);pairwise=model%metric=='precomputed'.and..not.allocated(model%metric_object)
    type is(radius_neighbors_classifier);pairwise=model%metric=='precomputed'.and..not.allocated(model%metric_object)
    type is(radius_neighbors_regressor);pairwise=model%metric=='precomputed'.and..not.allocated(model%metric_object)
    type is(kneighbors_regressor);pairwise=model%metric=='precomputed'.and..not.allocated(model%metric_object)
    type is(kneighbors_transformer);pairwise=model%bridge_pairwise()
    type is(radius_neighbors_transformer);pairwise=model%bridge_pairwise()
    type is(svr);pairwise=model%kernel=='precomputed'
    type is(nu_svr);pairwise=model%kernel=='precomputed'
    type is(one_class_svm);pairwise=model%kernel=='precomputed'
    type is(local_outlier_factor);pairwise=model%metric=='precomputed'.and..not.allocated(model%metric_object)
    type is(svc);pairwise=model%kernel=='precomputed'
    type is(nu_svc);pairwise=model%kernel=='precomputed'
    type is(kernel_ridge);pairwise=model%kernel=='precomputed'
    type is(kernel_pca);pairwise=model%kernel=='precomputed'
    type is(mds);pairwise=model%dissimilarity=='precomputed'
    type is(spectral_embedding);pairwise=.not.associated(model%affinity_function).and.any(model%affinity==[character(32)::'precomputed','precomputed_nearest_neighbors'])
  type is(tsne);pairwise=model%metric=='precomputed'.and..not.associated(model%metric_function)
    type is(frozen_estimator);pairwise=model%bridge_pairwise()
    type is(pipeline)
      if(.not.allocated(model%steps))return
      if(size(model%steps)==0)return
      if(model%steps(1)%action/='model')return
      if(allocated(model%steps(1)%model))pairwise=search_pairwise(model%steps(1)%model)
    end select
  end function
  function slice_search_x(model,x,rows,train) result(features)
    class(*),intent(in)::model
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::rows(:),train(:)
    real(dp),allocatable::features(:,:)
    if(search_pairwise(model))then
      call require(size(x,1)==size(x,2),'pairwise model selection requires square X')
      features=x(rows,train)
    else
      features=x(rows,:)
    end if
  end function
  subroutine check_meta_x(x)
    ! Meta-estimators check indexability; the child owns NaN/Inf validation.
    real(dp), intent(in) :: x(:,:)
    call require(size(x,1)>0.and.size(x,2)>0,'X must be nonempty')
  end subroutine
  subroutine check_meta_xy(x,n)
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: n
    call check_meta_x(x)
    call require(size(x,1)==n,'X and y sample counts differ')
  end subroutine
  recursive subroutine reset_search_clone(model)
    class(*), intent(inout) :: model
    type(pca)::fresh_pca
    type(truncated_svd)::fresh_svd
    type(ridge_classifier_cv)::fresh_ridge_cv
    type(ridge_classifier)::fresh_ridge_classifier
    integer :: i
    logical::handled
    call reset_imputer_fit(model,handled);if(handled)return
    call reset_dummy_fit(model,handled);if(handled)return
    call reset_theil_fit(model,handled);if(handled)return
    call reset_covariance(model,handled);if(handled)return
    call reset_outlier(model,handled);if(handled)return
    call reset_embedding(model,handled);if(handled)return
    call reset_kernel_feature(model,handled);if(handled)return
    call reset_manifold_fit(model,handled);if(handled)return
    call reset_kmeans_fit(model,handled);if(handled)return
    call reset_mixture_fit(model,handled);if(handled)return
    call reset_decomposition_fit(model,handled);if(handled)return
    call reset_composition_fit(model,handled)
    select type(model)
    class is(rfe)
      call reset_recursive_fit(model)
      if(allocated(model%estimator))call reset_search_clone(model%estimator)
    type is(sequential_feature_selector)
      call reset_sequential_fit(model)
      if(allocated(model%estimator))call reset_search_clone(model%estimator)
    type is(ridge_classifier_cv)
      fresh_ridge_cv%fit_intercept=model%fit_intercept;fresh_ridge_cv%class_weight_balanced=model%class_weight_balanced
      fresh_ridge_cv%store_cv_results=model%store_cv_results;fresh_ridge_cv%cv=model%cv;fresh_ridge_cv%scoring=model%scoring
      if(allocated(model%alphas))fresh_ridge_cv%alphas=model%alphas
      if(allocated(model%splits))fresh_ridge_cv%splits=model%splits
      model=fresh_ridge_cv
    type is(ridge_classifier)
      fresh_ridge_classifier%alpha=model%alpha;fresh_ridge_classifier%fit_intercept=model%fit_intercept
      fresh_ridge_classifier%class_weight_balanced=model%class_weight_balanced
      fresh_ridge_classifier%solver=model%solver;fresh_ridge_classifier%tol=model%tol
      fresh_ridge_classifier%max_iter=model%max_iter;fresh_ridge_classifier%random_state=model%random_state
      fresh_ridge_classifier%positive=model%positive;fresh_ridge_classifier%copy_x=model%copy_x
      model=fresh_ridge_classifier
    type is(nu_svc)
      call reset_nu_svc_fit(model)
    type is(svc)
      call reset_svc_fit(model)
    type is(pca)
      fresh_pca%n_components=model%n_components;fresh_pca%dimension_mode=model%dimension_mode
      fresh_pca%svd_solver=model%svd_solver;fresh_pca%whiten=model%whiten
      fresh_pca%power_iteration_normalizer=model%power_iteration_normalizer
      fresh_pca%iterated_power=model%iterated_power;fresh_pca%n_oversamples=model%n_oversamples
      fresh_pca%random_state=model%random_state;fresh_pca%variance_fraction=model%variance_fraction
      fresh_pca%tol=model%tol;model=fresh_pca
    type is(truncated_svd)
      fresh_svd%n_components=model%n_components;fresh_svd%algorithm=model%algorithm
      fresh_svd%n_iter=model%n_iter;fresh_svd%n_oversamples=model%n_oversamples
      fresh_svd%power_iteration_normalizer=model%power_iteration_normalizer
      fresh_svd%random_state=model%random_state;fresh_svd%tol=model%tol;model=fresh_svd
    type is(column_transformer)
      if(allocated(model%transformers))then
        do i=1,size(model%transformers)
          if(allocated(model%transformers(i)%model))call reset_search_clone(model%transformers(i)%model)
        end do
      end if
      if(allocated(model%remainder%model))call reset_search_clone(model%remainder%model)
    type is(feature_union)
      if(allocated(model%transformer_list))then
        do i=1,size(model%transformer_list)
          if(allocated(model%transformer_list(i)%model))call reset_search_clone(model%transformer_list(i)%model)
        end do
      end if
    type is(transformed_target_regressor)
      call reset_target_clone(model)
      if(allocated(model%regressor))call reset_search_clone(model%regressor)
      if(allocated(model%transformer))call reset_search_clone(model%transformer)
    type is(pipeline)
      call model%bridge_reset()
      if(allocated(model%steps)) then
        do i=1,size(model%steps)
          if(allocated(model%steps(i)%model)) call reset_search_clone(model%steps(i)%model)
        end do
      end if
    class default
      call reset_mlp_fit(model);call reset_matrix_regressor_clone(model)
      call reset_sgd_fit(model);call reset_svm_regression_clone(model)
      call reset_boosting_fit(model)
      call reset_forest_fit(model)
    end select
  end subroutine
  recursive logical function search_classifier(model) result(classifier)
    class(*), intent(in) :: model
    classifier=base_supported(model,.true.)
    select type(model)
    type is(frozen_estimator);classifier=model%bridge_kind()==1
    type is(bagging_classifier)
      classifier=.true.
    type is(mlp_classifier)
      classifier=.true.
    class is(rfe)
      classifier=recursive_kind(model)==1
    type is(pipeline)
      call require(allocated(model%steps),'search Pipeline steps are unallocated')
      call require(size(model%steps)>0,'search Pipeline must have steps')
      call require(allocated(model%steps(size(model%steps))%model),'search Pipeline final model is unallocated')
      classifier=model%bridge_kind()==1
    class is(random_forest_classifier)
      classifier=.true.
    type is(gradient_boosting_classifier)
      classifier=.true.
    end select
  end function
  recursive subroutine set_parameter(model,name,value,paired_bounds,batch,origin,consumed)
    class(*), intent(inout) :: model
    character(*), intent(in) :: name
    type(parameter_value), intent(in) :: value
    type(parameter_value), optional, intent(in) :: paired_bounds
    type(parameter_set),optional,intent(in)::batch
    character(*),optional,intent(in)::origin
    logical,optional,intent(inout)::consumed(:)
    integer :: separator,step,i
    logical :: done
    type(parameter_set)::mlp_parameters
    real(dp),allocatable::bounds(:)
    select type(model)
    type is(mlp_classifier)
      allocate(mlp_parameters%items(1));mlp_parameters%items(1)%name=name;mlp_parameters%items(1)%value=value
      call set_mlp_params(model,mlp_parameters);return
    type is(mlp_regressor)
      allocate(mlp_parameters%items(1));mlp_parameters%items(1)%name=name;mlp_parameters%items(1)%value=value
      call set_mlp_params(model,mlp_parameters);return
    end select
    if(present(batch).and.present(origin).and.present(consumed))then
      call set_gp_kernel_batch(model,name,batch,origin,consumed,done);if(done)return
    endif
    call set_gp_parameter(model,name,value,done,paired_bounds);if(done)return
    separator=index(name,'__')
    if(separator>0) then
      call require(separator>1.and.separator+1<len(name),'search invalid nested parameter name')
      select type(model)
      type is(birch)
        call require(name(:separator-1)=='n_clusters','unknown nested BIRCH parameter')
        call require(allocated(model%n_clusters_estimator),'nested BIRCH n_clusters estimator is unallocated')
        call set_parameter(model%n_clusters_estimator%estimator,name(separator+2:),value,paired_bounds,batch,origin,consumed)
        return
      type is(iterative_imputer)
        call require(name(:separator-1)=='estimator','search unknown IterativeImputer child')
        if(allocated(model%base_estimator))then
          call set_parameter(model%base_estimator,name(separator+2:),value,paired_bounds,batch,origin,consumed)
        else
          call set_parameter(model%estimator,name(separator+2:),value,paired_bounds,batch,origin,consumed)
        end if
        return
      type is(bagging_classifier)
        call require(name(:separator-1)=='estimator','search unknown Bagging child')
        call require(allocated(model%estimator),'search Bagging estimator is unallocated')
        call set_parameter(model%estimator,name(separator+2:),value,paired_bounds,batch,origin,consumed);return
      type is(bagging_regressor)
        call require(name(:separator-1)=='estimator','search unknown Bagging child')
        call require(allocated(model%estimator),'search Bagging estimator is unallocated')
        call set_parameter(model%estimator,name(separator+2:),value,paired_bounds,batch,origin,consumed);return
      type is(pipeline)
        step=model%named_step_index(name(:separator-1));call require(step>0,'search unknown Pipeline step')
        call require(model%steps(step)%action=='model','search cannot set nested parameter on passthrough')
        call require(allocated(model%steps(step)%model),'search Pipeline child is unallocated')
        call set_parameter(model%steps(step)%model,name(separator+2:),value,paired_bounds,batch,origin,consumed);return
      type is(feature_union)
        step=0
        if(allocated(model%transformer_list))then
          do i=1,size(model%transformer_list)
            if(allocated(model%transformer_list(i)%name))then
              if(model%transformer_list(i)%name==name(:separator-1))step=i
            end if
          end do
        end if
        call require(step>0,'search unknown FeatureUnion branch')
        call require(model%transformer_list(step)%action=='transform','search cannot parameterize inactive union branch')
        call require(allocated(model%transformer_list(step)%model),'search union child is unallocated')
        call set_parameter(model%transformer_list(step)%model,name(separator+2:),value,paired_bounds,batch,origin,consumed);return
      type is(column_transformer)
        if(name(:separator-1)=='remainder')then
          call require(model%remainder%action=='transform','search cannot parameterize inactive remainder')
          call require(allocated(model%remainder%model),'search remainder child is unallocated')
          call set_parameter(model%remainder%model,name(separator+2:),value,paired_bounds,batch,origin,consumed);return
        end if
        step=0
        if(allocated(model%transformers))then
          do i=1,size(model%transformers)
            if(allocated(model%transformers(i)%name))then
              if(model%transformers(i)%name==name(:separator-1))step=i
            end if
          end do
        end if
        call require(step>0,'search unknown ColumnTransformer branch')
        call require(model%transformers(step)%action=='transform','search cannot parameterize inactive column branch')
        call require(allocated(model%transformers(step)%model),'search column child is unallocated')
        call set_parameter(model%transformers(step)%model,name(separator+2:),value,paired_bounds,batch,origin,consumed);return
      class is(rfe)
        call require(name(:separator-1)=='estimator','search unknown recursive selector child')
        call require(allocated(model%estimator),'search recursive selector estimator is unallocated')
        call set_parameter(model%estimator,name(separator+2:),value,paired_bounds,batch,origin,consumed);return
      type is(sequential_feature_selector)
        call require(name(:separator-1)=='estimator','search unknown SequentialFeatureSelector child')
        call require(allocated(model%estimator),'search sequential selector estimator is unallocated')
        call set_parameter(model%estimator,name(separator+2:),value,paired_bounds,batch,origin,consumed);return
      type is(select_from_model)
        call require(name(:separator-1)=='estimator','search unknown SelectFromModel child')
        call require(allocated(model%estimator),'search selector estimator is unallocated')
        call set_parameter(model%estimator,name(separator+2:),value,paired_bounds,batch,origin,consumed);return
      type is(ransac_regressor)
        call require(name(:separator-1)=='estimator','search unknown RANSAC child')
        if(allocated(model%base_estimator))then
          call set_parameter(model%base_estimator,name(separator+2:),value,paired_bounds,batch,origin,consumed);return
        endif
        call require(name(separator+2:)=='fit_intercept','search unsupported RANSAC OLS parameter')
        call set_parameter(model,'fit_intercept',value,paired_bounds,batch,origin,consumed);return
      type is(adaboost_classifier)
        call require(name(:separator-1)=='estimator','search unknown AdaBoost child')
        if(name(separator+2:)=='random_state')then
          model%tree_random_state=value%as_integer();return
        end if
        call require(any(name(separator+2:)==[character(32)::'max_depth','min_samples_leaf','min_samples_split', &
          'max_features','criterion','splitter','min_impurity_decrease','max_leaf_nodes','ccp_alpha', &
          'min_weight_fraction_leaf']),'search unsupported AdaBoost tree parameter')
        call set_parameter(model,name(separator+2:),value,paired_bounds,batch,origin,consumed);return
      type is(adaboost_regressor)
        call require(name(:separator-1)=='estimator','search unknown AdaBoost child')
        if(name(separator+2:)=='random_state')then
          model%tree_random_state=value%as_integer();return
        end if
        call require(any(name(separator+2:)==[character(32)::'max_depth','min_samples_leaf','min_samples_split', &
          'max_features','criterion','splitter','min_impurity_decrease','max_leaf_nodes','ccp_alpha', &
          'min_weight_fraction_leaf']),'search unsupported AdaBoost tree parameter')
        call set_parameter(model,name(separator+2:),value,paired_bounds,batch,origin,consumed);return
      type is(transformed_target_regressor)
        select case(name(:separator-1))
        case('regressor')
          call require(allocated(model%regressor),'search target regressor is unallocated')
          call set_parameter(model%regressor,name(separator+2:),value,paired_bounds,batch,origin,consumed)
        case('transformer')
          call require(allocated(model%transformer),'search target transformer is unallocated')
          call set_parameter(model%transformer,name(separator+2:),value,paired_bounds,batch,origin,consumed)
        case default
          call require(.false.,'search unknown target-regressor child')
        end select
        return
      class default
        call require(.false.,'search estimator has no supported nested parameter')
      end select
    end if
    call set_imputer_parameter(model,name,value,done);if(done)return
    call set_dummy_parameter(model,name,value,done);if(done)return
    call set_theil_parameter(model,name,value,done);if(done)return
    call set_covariance_parameter(model,name,value,done);if(done)return
    call set_outlier_parameter(model,name,value,done);if(done)return
    call set_embedding_parameter(model,name,value,done);if(done)return
    call set_kernel_feature_parameter(model,name,value,done);if(done)return
    call set_kmeans_parameter(model,name,value,done);if(done)return
    call set_mixture_parameter(model,name,value,done);if(done)return
    call set_manifold_parameter(model,name,value,done);if(done)return
    call set_decomposition_parameter(model,name,value,done);if(done)return
    call set_neighbor_graph_parameter(model,name,value,done);if(done)return
    call set_agglomeration_parameter(model,name,value,done);if(done)return
    call set_birch_parameter(model,name,value,done);if(done)return
    call set_mean_shift_parameter(model,name,value,done);if(done)return
    call set_affinity_parameter(model,name,value,done);if(done)return
    call set_spectral_cluster_parameter(model,name,value,done);if(done)return
    call set_hdbscan_parameter(model,name,value,done);if(done)return
    call set_optics_parameter(model,name,value,done);if(done)return
    call set_dbscan_parameter(model,name,value,done);if(done)return
    call set_density_parameter(model,name,value,done);if(done)return
    call set_radius_parameter(model,name,value,done);if(done)return
    call set_knn_parameter(model,name,value,done);if(done)return
    done=.true.
    select type(model)
    type is(feature_union)
      select case(name)
      case('verbose_feature_names_out');model%verbose_feature_names_out=value%as_logical()
      case default;done=.false.
      end select
    type is(column_transformer)
      select case(name)
      case('sparse_threshold');model%sparse_threshold=value%as_real()
      case('verbose_feature_names_out');model%verbose_feature_names_out=value%as_logical()
      case default;done=.false.
      end select
    type is(bagging_classifier)
      select case(name)
      case('n_estimators');model%n_estimators=value%as_integer()
      case('random_state');model%random_state=value%as_integer()
      case('bootstrap');model%bootstrap=value%as_logical()
      case('bootstrap_features');model%bootstrap_features=value%as_logical()
      case('warm_start');model%warm_start=value%as_logical()
      case('oob_score');model%oob_score=value%as_logical()
      case('max_samples')
        model%max_samples=0;model%max_samples_fraction=0
        if(value%kind==1)then
          model%max_samples_fraction=value%as_real()
          call require(model%max_samples_fraction>0,'Bagging max_samples fraction must be positive')
        else
          model%max_samples=value%as_integer()
          call require(model%max_samples>0,'Bagging max_samples count must be positive')
        end if
      case('max_features')
        model%max_features=0;model%max_features_fraction=0
        if(value%kind==1)then
          model%max_features_fraction=value%as_real()
          call require(model%max_features_fraction>0,'Bagging max_features fraction must be positive')
        else
          model%max_features=value%as_integer()
          call require(model%max_features>0,'Bagging max_features count must be positive')
        end if
      case default;done=.false.
      end select
    type is(bagging_regressor)
      select case(name)
      case('n_estimators');model%n_estimators=value%as_integer()
      case('random_state');model%random_state=value%as_integer()
      case('bootstrap');model%bootstrap=value%as_logical()
      case('bootstrap_features');model%bootstrap_features=value%as_logical()
      case('warm_start');model%warm_start=value%as_logical()
      case('oob_score');model%oob_score=value%as_logical()
      case('max_samples')
        model%max_samples=0;model%max_samples_fraction=0
        if(value%kind==1)then
          model%max_samples_fraction=value%as_real()
          call require(model%max_samples_fraction>0,'Bagging max_samples fraction must be positive')
        else
          model%max_samples=value%as_integer()
          call require(model%max_samples>0,'Bagging max_samples count must be positive')
        end if
      case('max_features')
        model%max_features=0;model%max_features_fraction=0
        if(value%kind==1)then
          model%max_features_fraction=value%as_real()
          call require(model%max_features_fraction>0,'Bagging max_features fraction must be positive')
        else
          model%max_features=value%as_integer()
          call require(model%max_features>0,'Bagging max_features count must be positive')
        end if
      case default;done=.false.
      end select

    type is(transformed_target_regressor)
      select case(name)
      case('check_inverse');model%check_inverse=value%as_logical()
      case default;done=.false.
      end select
    type is(hist_gradient_boosting_regressor)
      select case(name)
      case('max_iter');model%max_iter=value%as_integer()
      case('max_leaf_nodes')
        model%max_leaf_nodes=0
        if(value%kind/=5) then
          model%max_leaf_nodes=value%as_integer()
          call require(model%max_leaf_nodes>=2,'histogram search max_leaf_nodes must be at least two or None')
        end if
      case('max_depth')
        model%max_depth=0
        if(value%kind/=5) then
          model%max_depth=value%as_integer()
          call require(model%max_depth>0,'histogram search max_depth must be positive or None')
        end if
      case('min_samples_leaf');model%min_samples_leaf=value%as_integer()
      case('max_bins');model%max_bins=value%as_integer()
      case('random_state');model%random_state=value%as_integer()
      case('n_iter_no_change');model%n_iter_no_change=value%as_integer()
      case('learning_rate');model%learning_rate=value%as_real()
      case('l2_regularization');model%l2_regularization=value%as_real()
      case('max_features');model%max_features=value%as_real()
      case('tol');model%tol=value%as_real()
      case('warm_start');model%warm_start=value%as_logical()
      case('early_stopping')
        if(value%kind==4) then
          call require(value%as_text()=='auto','histogram early_stopping text must be auto')
          model%early_stopping_mode='auto'
        else
          model%early_stopping_mode='explicit';model%early_stopping=value%as_logical()
        end if
      case('early_stopping_mode');model%early_stopping_mode=value%as_text()
      case('validation_count');model%validation_count=value%as_integer()
      case('validation_fraction')
        model%validation_count=0
        select case(value%kind)
        case(5);model%validation_fraction=0
        case(2)
          model%validation_count=value%as_integer();model%validation_fraction=0
          call require(model%validation_count>0,'histogram search validation count must be positive')
        case default
          model%validation_fraction=value%as_real()
          if(.not.ieee_is_finite(model%validation_fraction)) then
            call require(.false.,'HistGradientBoosting validation_fraction must be finite');return
          end if
          call require(model%validation_fraction>0.and.model%validation_fraction<1, &
            'histogram search validation fraction must be in (0,1)')
        end select
      case('scoring')
        model%scoring='default';if(value%kind/=5) model%scoring=value%as_text()
      case('loss');model%loss=value%as_text()
      case('monotonic_cst')
        call require(value%kind==5,'histogram search monotonic_cst replacement supports only None')
        if(allocated(model%monotonic_cst)) deallocate(model%monotonic_cst)
      case('categorical_features')
        if(value%kind/=5) call require(value%as_text()=='from_dtype', &
          'histogram categorical_features replacement supports None or from_dtype')
        if(allocated(model%categorical_features)) deallocate(model%categorical_features)
        if(allocated(model%categorical_indices)) deallocate(model%categorical_indices)
      case('interaction_cst')
        model%interaction_cst='none';if(value%kind/=5) model%interaction_cst=value%as_text()
        if(allocated(model%interaction_groups)) deallocate(model%interaction_groups)
      case('quantile');model%quantile=value%as_real()
      case default;done=.false.
      end select
    type is(hist_gradient_boosting_classifier)
      select case(name)
      case('max_iter');model%max_iter=value%as_integer()
      case('max_leaf_nodes')
        model%max_leaf_nodes=0
        if(value%kind/=5) then
          model%max_leaf_nodes=value%as_integer()
          call require(model%max_leaf_nodes>=2,'histogram search max_leaf_nodes must be at least two or None')
        end if
      case('max_depth')
        model%max_depth=0
        if(value%kind/=5) then
          model%max_depth=value%as_integer()
          call require(model%max_depth>0,'histogram search max_depth must be positive or None')
        end if
      case('min_samples_leaf');model%min_samples_leaf=value%as_integer()
      case('max_bins');model%max_bins=value%as_integer()
      case('random_state');model%random_state=value%as_integer()
      case('n_iter_no_change');model%n_iter_no_change=value%as_integer()
      case('learning_rate');model%learning_rate=value%as_real()
      case('l2_regularization');model%l2_regularization=value%as_real()
      case('max_features');model%max_features=value%as_real()
      case('tol');model%tol=value%as_real()
      case('warm_start');model%warm_start=value%as_logical()
      case('early_stopping')
        if(value%kind==4) then
          call require(value%as_text()=='auto','histogram early_stopping text must be auto')
          model%early_stopping_mode='auto'
        else
          model%early_stopping_mode='explicit';model%early_stopping=value%as_logical()
        end if
      case('early_stopping_mode');model%early_stopping_mode=value%as_text()
      case('validation_count');model%validation_count=value%as_integer()
      case('validation_fraction')
        model%validation_count=0
        select case(value%kind)
        case(5);model%validation_fraction=0
        case(2)
          model%validation_count=value%as_integer();model%validation_fraction=0
          call require(model%validation_count>0,'histogram search validation count must be positive')
        case default
          model%validation_fraction=value%as_real()
          if(.not.ieee_is_finite(model%validation_fraction)) then
            call require(.false.,'HistGradientBoosting validation_fraction must be finite');return
          end if
          call require(model%validation_fraction>0.and.model%validation_fraction<1, &
            'histogram search validation fraction must be in (0,1)')
        end select
      case('scoring')
        model%scoring='default';if(value%kind/=5) model%scoring=value%as_text()
      case('loss');model%loss=value%as_text()
      case('monotonic_cst')
        call require(value%kind==5,'histogram search monotonic_cst replacement supports only None')
        if(allocated(model%monotonic_cst)) deallocate(model%monotonic_cst)
      case('categorical_features')
        if(value%kind/=5) call require(value%as_text()=='from_dtype', &
          'histogram categorical_features replacement supports None or from_dtype')
        if(allocated(model%categorical_features)) deallocate(model%categorical_features)
        if(allocated(model%categorical_indices)) deallocate(model%categorical_indices)
      case('interaction_cst')
        model%interaction_cst='none';if(value%kind/=5) model%interaction_cst=value%as_text()
        if(allocated(model%interaction_groups)) deallocate(model%interaction_groups)
      case('class_weight')
        model%class_weight='none';if(value%kind/=5) model%class_weight=value%as_text()
        if(allocated(model%class_weights)) deallocate(model%class_weights)
      case default;done=.false.
      end select
    type is(quantile_regressor)
      select case(name)
      case('quantile');model%quantile=value%as_real()
      case('alpha');model%alpha=value%as_real()
      case('fit_intercept');model%fit_intercept=value%as_logical()
      case('tol');model%tol=value%as_real()
      case('max_iter');model%max_iter=value%as_integer()
      case default;done=.false.
      end select
    type is(pipeline)
      step=model%named_step_index(name);call require(step>0,'search unknown Pipeline parameter')
      call require(value%as_text()=='passthrough','search Pipeline replacement requires passthrough or a callback')
      model%steps(step)%action='passthrough'
    class is(logistic_regression)
      select case(name)
      case('l1_ratio')
        select type(model)
        type is(logistic_regression)
          model%l1_ratio=-1;if(value%kind/=5)model%l1_ratio=value%as_real()
        class default;done=.false.
        end select
      case('dual');model%dual=value%as_logical()
      case('intercept_scaling');model%intercept_scaling=value%as_real()
      case('random_state');model%random_state=value%as_integer()
      case('warm_start')
        select type(model)
        type is(logistic_regression);model%warm_start=value%as_logical()
        class default;done=.false.
        end select
      case('C');model%c=value%as_real()
      case('solver');model%solver=value%as_text()
      case('penalty')
        model%penalty='none';if(value%kind/=5)model%penalty=value%as_text()
      case('multi_class');model%multi_class=value%as_text()
      case('class_weight')
        if(value%kind==5)then
          call model%set_class_weight('none')
        else
          call model%set_class_weight(value%as_text())
        end if
      case('tol');model%tol=value%as_real()
      case('max_iter');model%max_iter=value%as_integer()
      case('fit_intercept');model%fit_intercept=value%as_logical()
      case default;done=.false.
      end select
    type is(ransac_regressor)
      select case(name)
      case('min_samples')
        select case(value%kind)
        case(1);call model%set_min_samples(value%as_real())
        case(2);call model%set_min_samples(value%as_integer())
        case(4)
          call require(value%as_text()=='none','RANSAC min_samples text must be none')
          call model%clear_min_samples()
        case default;done=.false.
        end select
      case('residual_threshold')
        if(value%kind==4)then
          call require(value%as_text()=='none','RANSAC threshold text must be none')
          model%residual_threshold=-1
        else
          model%residual_threshold=value%as_real()
          call require(ieee_is_finite(model%residual_threshold),'RANSAC threshold must be finite')
          call require(model%residual_threshold>=0,'RANSAC threshold must be nonnegative')
        end if
      case('max_trials');model%max_trials=value%as_integer()
      case('max_skips');model%max_skips=value%as_integer()
      case('stop_n_inliers');model%stop_n_inliers=value%as_integer()
      case('stop_score');model%stop_score=value%as_real()
      case('stop_probability');model%stop_probability=value%as_real()
      case('random_state');model%random_state=value%as_integer()
      case('fit_intercept');model%fit_intercept=value%as_logical()
      case('loss');model%loss=value%as_text()
      case default;done=.false.
      end select
    type is(ard_regression)
      select case(name)
      case('max_iter');model%max_iter=value%as_integer()
      case('tol');model%tol=value%as_real()
      case('alpha_1');model%alpha_1=value%as_real()
      case('alpha_2');model%alpha_2=value%as_real()
      case('lambda_1');model%lambda_1=value%as_real()
      case('lambda_2');model%lambda_2=value%as_real()
      case('threshold_lambda');model%threshold_lambda=value%as_real()
      case('fit_intercept');model%fit_intercept=value%as_logical()
      case('compute_score');model%compute_score=value%as_logical()
      case default;done=.false.
      end select
    type is(bayesian_ridge)
      select case(name)
      case('max_iter');model%max_iter=value%as_integer()
      case('tol');model%tol=value%as_real()
      case('alpha_1');model%alpha_1=value%as_real()
      case('alpha_2');model%alpha_2=value%as_real()
      case('lambda_1');model%lambda_1=value%as_real()
      case('lambda_2');model%lambda_2=value%as_real()
      case('alpha_init','lambda_init')
        if(value%kind==4)then
          call require(value%as_text()=='none','BayesianRidge initial precision text must be none')
          if(name=='alpha_init')model%alpha_init=-1
          if(name=='lambda_init')model%lambda_init=-1
        else
          call require(ieee_is_finite(value%as_real()).and.value%as_real()>=0,'invalid BayesianRidge initial precision')
          if(name=='alpha_init')model%alpha_init=value%as_real()
          if(name=='lambda_init')model%lambda_init=value%as_real()
        end if
      case('fit_intercept');model%fit_intercept=value%as_logical()
      case('compute_score');model%compute_score=value%as_logical()
      case default;done=.false.
      end select
    type is(huber_regressor)
      select case(name)
      case('epsilon');model%epsilon=value%as_real()
      case('alpha');model%alpha=value%as_real()
      case('tol');model%tol=value%as_real()
      case('max_iter');model%max_iter=value%as_integer()
      case('fit_intercept');model%fit_intercept=value%as_logical()
      case('warm_start');model%warm_start=value%as_logical()
      case default;done=.false.
      end select
    class is(tweedie_regressor)
      select case(name)
      case('power','link')
        select type(model)
        type is(tweedie_regressor)
          if(name=='power')model%power=value%as_real()
          if(name=='link')model%link=value%as_text()
        class default;done=.false.
        end select
      case('solver');model%solver=value%as_text()
      case('alpha');model%alpha=value%as_real()
      case('tol');model%tol=value%as_real()
      case('max_iter');model%max_iter=value%as_integer()
      case('fit_intercept');model%fit_intercept=value%as_logical()
      case('warm_start');model%warm_start=value%as_logical()
      case default;done=.false.
      end select
    type is(perceptron)
      select case(name)
      case('penalty');model%penalty=value%as_text()
      case('alpha');model%alpha=value%as_real()
      case('l1_ratio');model%l1_ratio=value%as_real()
      case('eta0');model%eta0=value%as_real()
      case('tol');model%tol=value%as_real()
      case('max_iter');model%max_iter=value%as_integer()
      case('n_iter_no_change');model%n_iter_no_change=value%as_integer()
      case('random_state');model%random_state=value%as_integer()
      case('shuffle');model%shuffle=value%as_logical()
      case('fit_intercept');model%fit_intercept=value%as_logical()
      case('warm_start');model%warm_start=value%as_logical()
      case('early_stopping');model%early_stopping=value%as_logical()
      case('validation_fraction');model%validation_fraction=value%as_real()
      case default;done=.false.
      end select
    type is(passive_aggressive_classifier)
      select case(name)
      case('C');model%c=value%as_real()
      case('tol');model%tol=value%as_real()
      case('max_iter');model%max_iter=value%as_integer()
      case('n_iter_no_change');model%n_iter_no_change=value%as_integer()
      case('average');model%average=value%as_integer()
      case('random_state');model%random_state=value%as_integer()
      case('shuffle');model%shuffle=value%as_logical()
      case('fit_intercept');model%fit_intercept=value%as_logical()
      case('warm_start');model%warm_start=value%as_logical()
      case('early_stopping');model%early_stopping=value%as_logical()
      case('validation_fraction');model%validation_fraction=value%as_real()
      case('loss');model%loss=value%as_text()
      case default;done=.false.
      end select
    type is(passive_aggressive_regressor)
      select case(name)
      case('C');model%c=value%as_real()
      case('tol');model%tol=value%as_real()
      case('max_iter');model%max_iter=value%as_integer()
      case('n_iter_no_change');model%n_iter_no_change=value%as_integer()
      case('average');model%average=value%as_integer()
      case('random_state');model%random_state=value%as_integer()
      case('shuffle');model%shuffle=value%as_logical()
      case('fit_intercept');model%fit_intercept=value%as_logical()
      case('warm_start');model%warm_start=value%as_logical()
      case('early_stopping');model%early_stopping=value%as_logical()
      case('validation_fraction');model%validation_fraction=value%as_real()
      case('loss');model%loss=value%as_text()
      case('epsilon');model%epsilon=value%as_real()
      case default;done=.false.
      end select
    type is(ridge_classifier_cv)
      select case(name)
      case('cv');model%cv=value%as_integer()
      case('scoring')
        model%scoring='auto'
        if(value%kind/=5)model%scoring=value%as_text()
      case('fit_intercept');model%fit_intercept=value%as_logical()
      case('store_cv_results');model%store_cv_results=value%as_logical()
      case('class_weight')
        model%class_weight_balanced=.false.
        if(value%kind/=5)then
          call require(value%as_text()=='balanced','RidgeClassifierCV class_weight requires balanced or None')
          model%class_weight_balanced=.true.
        end if
      case default;done=.false.
      end select
    type is(ridge_classifier)
      select case(name)
      case('alpha');model%alpha=value%as_real()
      case('solver');model%solver=value%as_text()
      case('tol');model%tol=value%as_real()
      case('positive');model%positive=value%as_logical()
      case('copy_X');model%copy_x=value%as_logical()
      case('max_iter')
        model%max_iter=-1
        if(value%kind/=5)model%max_iter=value%as_integer()
      case('random_state')
        model%random_state=0
        if(value%kind/=5)model%random_state=value%as_integer()
      case('fit_intercept');model%fit_intercept=value%as_logical()
      case('class_weight')
        model%class_weight_balanced=.false.
        if(value%kind/=5)then
          call require(value%as_text()=='balanced','RidgeClassifier class_weight requires balanced or None')
          model%class_weight_balanced=.true.
        end if
      case default;done=.false.
      end select
    class is(elastic_net_cv)
      select case(name)
      case('alphas')
        if(allocated(model%alphas))deallocate(model%alphas)
        if(value%kind/=5)model%alphas=value%as_real_vector()
      case('l1_ratio')
        select type(model)
        type is(lasso_cv)
          call require(.false.,'LassoCV does not expose l1_ratio')
        class default
          if(value%kind==6)then
            model%l1_ratios=value%as_real_vector()
          else
            model%l1_ratios=[value%as_real()]
          end if
        end select
      case('cv')
        model%cv=value%as_integer()
        if(allocated(model%splits))deallocate(model%splits)
      case('n_alphas');model%n_alphas=value%as_integer()
      case('eps');model%eps=value%as_real()
      case('tol');model%tol=value%as_real()
      case('max_iter');model%max_iter=value%as_integer()
      case('fit_intercept');model%fit_intercept=value%as_logical()
      case('positive');model%positive=value%as_logical()
      case('random_state');model%random_state=value%as_integer()
      case('selection');model%selection=value%as_text()
      case('precompute')
        if(value%kind==3)then
          model%precompute='false'
          if(value%as_logical())model%precompute='true'
        else
          call require(value%as_text()=='auto','search coordinate CV precompute requires bool or auto')
          model%precompute='auto'
        end if
      case default;done=.false.
      end select
    class is(linear_regression)
      select case(name)
      case('fit_intercept');model%fit_intercept=value%as_logical()
      case('alpha')
        select type(model)
        type is(ridge)
          model%alpha=value%as_real()
          if(allocated(model%alpha_per_target))deallocate(model%alpha_per_target)
        class is(elastic_net);model%alpha=value%as_real()
        class default;done=.false.
        end select
      case('l1_ratio','tol','max_iter','solver','random_state','positive')
        select type(model)
        type is(ridge)
          select case(name)
          case('tol');model%tol=value%as_real()
          case('max_iter');model%max_iter=value%as_integer()
          case('solver');model%solver=value%as_text()
          case('random_state');model%random_state=value%as_integer()
          case('positive');model%positive=value%as_logical()
          case default;done=.false.
          end select
        class is(elastic_net)
          select case(name)
          case('l1_ratio');model%l1_ratio=value%as_real()
          case('tol');model%tol=value%as_real()
          case('max_iter');model%max_iter=value%as_integer()
          case default;done=.false.
          end select
        class default;done=.false.
        end select
      case default;done=.false.
      end select
    type is(kneighbors_classifier)
      select case(name)
      case('n_neighbors');model%n_neighbors=value%as_integer()
      case('weights');model%weights=value%as_text()
      case('metric');model%metric=value%as_text()
      case('p');model%p=value%as_real()
      case default;done=.false.
      end select
    type is(kneighbors_regressor)
      select case(name)
      case('n_neighbors');model%n_neighbors=value%as_integer()
      case('weights');model%weights=value%as_text()
      case('metric');model%metric=value%as_text()
      case('p');model%p=value%as_real()
      case default;done=.false.
      end select
    class is(decision_tree_classifier)
      select case(name)
      case('max_leaf_nodes')
        model%max_leaf_nodes=0
        if(value%kind/=5)model%max_leaf_nodes=value%as_integer()
      case('min_weight_fraction_leaf');model%min_weight_fraction_leaf=value%as_real()
      case('ccp_alpha');model%ccp_alpha=value%as_real()
      case('max_depth')
        model%max_depth=unlimited_tree_depth
        if(value%kind/=5)model%max_depth=value%as_integer()
      case('min_samples_leaf')
        if(value%kind==1)then
          call model%set_min_samples_leaf(value%as_real())
        else
          call model%set_min_samples_leaf(value%as_integer())
        end if
      case('min_samples_split')
        if(value%kind==1)then
          call model%set_min_samples_split(value%as_real())
        else
          call model%set_min_samples_split(value%as_integer())
        end if
      case('max_features')
        select case(value%kind)
        case(1);call model%set_max_features(value%as_real())
        case(5);call model%set_max_features(1._dp)
        case(4);call model%set_max_features(value%as_text())
        case default;call model%set_max_features(value%as_integer())
        end select
      case('random_state');model%random_state=value%as_integer()
      case('criterion');model%criterion=value%as_text()
      case('min_impurity_decrease');model%min_impurity_decrease=value%as_real()
      case default;done=.false.
      end select
    class is(decision_tree_regressor)
      select case(name)
      case('max_leaf_nodes')
        model%max_leaf_nodes=0
        if(value%kind/=5)model%max_leaf_nodes=value%as_integer()
      case('min_weight_fraction_leaf');model%min_weight_fraction_leaf=value%as_real()
      case('ccp_alpha');model%ccp_alpha=value%as_real()
      case('criterion');model%criterion=value%as_text()
      case('max_depth')
        model%max_depth=unlimited_tree_depth
        if(value%kind/=5)model%max_depth=value%as_integer()
      case('min_samples_leaf')
        if(value%kind==1)then
          call model%set_min_samples_leaf(value%as_real())
        else
          call model%set_min_samples_leaf(value%as_integer())
        end if
      case('min_samples_split')
        if(value%kind==1)then
          call model%set_min_samples_split(value%as_real())
        else
          call model%set_min_samples_split(value%as_integer())
        end if
      case('max_features')
        select case(value%kind)
        case(1);call model%set_max_features(value%as_real())
        case(5);call model%set_max_features(1._dp)
        case(4);call model%set_max_features(value%as_text())
        case default;call model%set_max_features(value%as_integer())
        end select
      case('random_state');model%random_state=value%as_integer()
      case('min_impurity_decrease');model%min_impurity_decrease=value%as_real()
      case default;done=.false.
      end select
    type is(gaussian_nb)
      select case(name)
      case('var_smoothing');model%var_smoothing=value%as_real()
      case default;done=.false.
      end select
    class is(multinomial_nb)
      select case(name)
      case('alpha');model%alpha=value%as_real()
      case('fit_prior');model%fit_prior=value%as_logical()
      case default;done=.false.
      end select
    type is(sgd_regressor)
      select case(name)
      case('early_stopping');model%early_stopping=value%as_logical()
      case('validation_fraction');model%validation_fraction=value%as_real()
      case('epsilon');model%epsilon=value%as_real()
      case('l1_ratio');model%l1_ratio=value%as_real()
      case('warm_start');model%warm_start=value%as_logical()
      case('average');model%average=value%as_integer()
      case('random_state');model%random_state=value%as_integer()
      case('n_iter_no_change');model%n_iter_no_change=value%as_integer()
      case('alpha');model%alpha=value%as_real()
      case('eta0');model%eta0=value%as_real()
      case('power_t');model%power_t=value%as_real()
      case('tol');model%tol=value%as_real()
      case('max_iter');model%max_iter=value%as_integer()
      case('loss');model%loss=value%as_text()
      case('penalty');model%penalty=value%as_text()
      case('learning_rate');model%learning_rate=value%as_text()
      case('fit_intercept');model%fit_intercept=value%as_logical()
      case('shuffle');model%shuffle=value%as_logical()
      case default;done=.false.
      end select
    type is(sgd_classifier)
      select case(name)
      case('early_stopping');model%early_stopping=value%as_logical()
      case('validation_fraction');model%validation_fraction=value%as_real()
      case('epsilon');model%epsilon=value%as_real()
      case('l1_ratio');model%l1_ratio=value%as_real()
      case('warm_start');model%warm_start=value%as_logical()
      case('average');model%average=value%as_integer()
      case('random_state');model%random_state=value%as_integer()
      case('n_iter_no_change');model%n_iter_no_change=value%as_integer()
      case('alpha');model%alpha=value%as_real()
      case('eta0');model%eta0=value%as_real()
      case('power_t');model%power_t=value%as_real()
      case('tol');model%tol=value%as_real()
      case('max_iter');model%max_iter=value%as_integer()
      case('loss');model%loss=value%as_text()
      case('penalty');model%penalty=value%as_text()
      case('learning_rate');model%learning_rate=value%as_text()
      case('fit_intercept');model%fit_intercept=value%as_logical()
      case('shuffle');model%shuffle=value%as_logical()
      case default;done=.false.
      end select
    class is(random_forest_classifier)
      select case(name)
      case('warm_start');model%warm_start=value%as_logical()
      case('oob_score');model%oob_score=value%as_logical()
      case('bootstrap');call model%set_bootstrap(value%as_logical())
      case('max_leaf_nodes')
        model%max_leaf_nodes=0
        if(value%kind/=5)model%max_leaf_nodes=value%as_integer()
      case('min_weight_fraction_leaf');model%min_weight_fraction_leaf=value%as_real()
      case('ccp_alpha');model%ccp_alpha=value%as_real()
      case('criterion');model%criterion=value%as_text()
      case('class_weight');model%class_weight=value%as_text()
      case('max_samples')
        if(value%kind==1)then
          call model%set_max_samples(value%as_real())
        else
          call model%set_max_samples(value%as_integer())
        end if
      case('min_impurity_decrease');model%min_impurity_decrease=value%as_real()
      case('n_estimators');model%n_estimators=value%as_integer()
      case('max_depth')
        model%max_depth=unlimited_tree_depth
        if(value%kind/=5)model%max_depth=value%as_integer()
      case('min_samples_leaf')
        if(value%kind==1)then
          call model%set_min_samples_leaf(value%as_real())
        else
          call model%set_min_samples_leaf(value%as_integer())
        end if
      case('min_samples_split')
        if(value%kind==1)then
          call model%set_min_samples_split(value%as_real())
        else
          call model%set_min_samples_split(value%as_integer())
        end if
      case('max_features')
        select case(value%kind)
        case(1);call model%set_max_features(value%as_real())
        case(5);call model%set_max_features(1._dp)
        case(4);call model%set_max_features(value%as_text())
        case default;call model%set_max_features(value%as_integer())
        end select
      case('random_state');model%random_state=value%as_integer()
      case default;done=.false.
      end select
    class is(random_forest_regressor)
      select case(name)
      case('warm_start');model%warm_start=value%as_logical()
      case('oob_score');model%oob_score=value%as_logical()
      case('bootstrap');call model%set_bootstrap(value%as_logical())
      case('max_leaf_nodes')
        model%max_leaf_nodes=0
        if(value%kind/=5)model%max_leaf_nodes=value%as_integer()
      case('min_weight_fraction_leaf');model%min_weight_fraction_leaf=value%as_real()
      case('ccp_alpha');model%ccp_alpha=value%as_real()
      case('criterion');model%criterion=value%as_text()
      case('max_samples')
        if(value%kind==1)then
          call model%set_max_samples(value%as_real())
        else
          call model%set_max_samples(value%as_integer())
        end if
      case('min_impurity_decrease');model%min_impurity_decrease=value%as_real()
      case('n_estimators');model%n_estimators=value%as_integer()
      case('max_depth')
        model%max_depth=unlimited_tree_depth
        if(value%kind/=5)model%max_depth=value%as_integer()
      case('min_samples_leaf')
        if(value%kind==1)then
          call model%set_min_samples_leaf(value%as_real())
        else
          call model%set_min_samples_leaf(value%as_integer())
        end if
      case('min_samples_split')
        if(value%kind==1)then
          call model%set_min_samples_split(value%as_real())
        else
          call model%set_min_samples_split(value%as_integer())
        end if
      case('max_features')
        select case(value%kind)
        case(1);call model%set_max_features(value%as_real())
        case(5);call model%set_max_features(1._dp)
        case(4);call model%set_max_features(value%as_text())
        case default;call model%set_max_features(value%as_integer())
        end select
      case('random_state');model%random_state=value%as_integer()
      case default;done=.false.
      end select
    type is(adaboost_classifier)
      select case(name)
      case('n_estimators');model%n_estimators=value%as_integer()
      case('random_state');model%random_state=value%as_integer()
      case('tree_random_state');model%tree_random_state=value%as_integer()
      case('learning_rate');model%learning_rate=value%as_real()
      case('max_depth')
        model%max_depth=unlimited_tree_depth
        if(value%kind/=5)model%max_depth=value%as_integer()
      case('criterion');model%criterion=value%as_text()
      case('splitter');model%splitter=value%as_text()
      case('min_impurity_decrease');model%min_impurity_decrease=value%as_real()
      case('max_leaf_nodes')
        model%max_leaf_nodes=0
        if(value%kind/=5)model%max_leaf_nodes=value%as_integer()
      case('ccp_alpha');model%ccp_alpha=value%as_real()
      case('min_weight_fraction_leaf');model%min_weight_fraction_leaf=value%as_real()
      case('min_samples_leaf')
        if(value%kind==1)then
          call model%set_min_samples_leaf(value%as_real())
        else
          call model%set_min_samples_leaf(value%as_integer())
        end if
      case('min_samples_split')
        if(value%kind==1)then
          call model%set_min_samples_split(value%as_real())
        else
          call model%set_min_samples_split(value%as_integer())
        end if
      case('max_features')
        select case(value%kind)
        case(1);call model%set_max_features(value%as_real())
        case(3);done=.false.
        case(5);call model%set_max_features(1._dp)
        case(4);call model%set_max_features(value%as_text())
        case default;call model%set_max_features(value%as_integer())
        end select
      case default;done=.false.
      end select
    type is(adaboost_regressor)
      select case(name)
      case('n_estimators');model%n_estimators=value%as_integer()
      case('random_state');model%random_state=value%as_integer()
      case('tree_random_state');model%tree_random_state=value%as_integer()
      case('learning_rate');model%learning_rate=value%as_real()
      case('max_depth')
        model%max_depth=unlimited_tree_depth
        if(value%kind/=5)model%max_depth=value%as_integer()
      case('criterion');model%criterion=value%as_text()
      case('splitter');model%splitter=value%as_text()
      case('min_impurity_decrease');model%min_impurity_decrease=value%as_real()
      case('max_leaf_nodes')
        model%max_leaf_nodes=0
        if(value%kind/=5)model%max_leaf_nodes=value%as_integer()
      case('ccp_alpha');model%ccp_alpha=value%as_real()
      case('min_weight_fraction_leaf');model%min_weight_fraction_leaf=value%as_real()
      case('min_samples_leaf')
        if(value%kind==1)then
          call model%set_min_samples_leaf(value%as_real())
        else
          call model%set_min_samples_leaf(value%as_integer())
        end if
      case('min_samples_split')
        if(value%kind==1)then
          call model%set_min_samples_split(value%as_real())
        else
          call model%set_min_samples_split(value%as_integer())
        end if
      case('max_features')
        select case(value%kind)
        case(1);call model%set_max_features(value%as_real())
        case(3);done=.false.
        case(5);call model%set_max_features(1._dp)
        case(4);call model%set_max_features(value%as_text())
        case default;call model%set_max_features(value%as_integer())
        end select
      case('loss');model%loss=value%as_text()
      case default;done=.false.
      end select
    type is(gradient_boosting_classifier)
      select case(name)
      case('n_iter_no_change');model%n_iter_no_change=value%as_integer()
      case('validation_fraction');model%validation_fraction=value%as_real()
      case('tol');model%tol=value%as_real()
      case('subsample');model%subsample=value%as_real()
      case('warm_start');model%warm_start=value%as_logical()
      case('criterion');model%criterion=value%as_text()
      case('max_leaf_nodes')
        model%max_leaf_nodes=0
        if(value%kind/=5)model%max_leaf_nodes=value%as_integer()
      case('min_weight_fraction_leaf');model%min_weight_fraction_leaf=value%as_real()
      case('ccp_alpha');model%ccp_alpha=value%as_real()
      case('init_zero');model%init_zero=value%as_logical()
      case('min_impurity_decrease');model%min_impurity_decrease=value%as_real()
      case('n_estimators');model%n_estimators=value%as_integer()
      case('max_depth')
        model%max_depth=unlimited_tree_depth
        if(value%kind/=5)model%max_depth=value%as_integer()
      case('min_samples_leaf')
        if(value%kind==1)then
          call model%set_min_samples_leaf(value%as_real())
        else
          call model%set_min_samples_leaf(value%as_integer())
        end if
      case('random_state');model%random_state=value%as_integer()
      case('learning_rate');model%learning_rate=value%as_real()
      case('min_samples_split')
        if(value%kind==1)then
          call model%set_min_samples_split(value%as_real())
        else
          call model%set_min_samples_split(value%as_integer())
        end if
      case('max_features')
        select case(value%kind)
        case(1);call model%set_max_features(value%as_real())
        case(5);call model%set_max_features(1._dp)
        case(4);call model%set_max_features(value%as_text())
        case default;call model%set_max_features(value%as_integer())
        end select
      case('loss');model%loss=value%as_text()
      case default;done=.false.
      end select
    type is(gradient_boosting_regressor)
      select case(name)
      case('n_iter_no_change');model%n_iter_no_change=value%as_integer()
      case('validation_fraction');model%validation_fraction=value%as_real()
      case('tol');model%tol=value%as_real()
      case('subsample');model%subsample=value%as_real()
      case('warm_start');model%warm_start=value%as_logical()
      case('n_estimators');model%n_estimators=value%as_integer()
      case('max_depth')
        model%max_depth=unlimited_tree_depth
        if(value%kind/=5)model%max_depth=value%as_integer()
      case('min_samples_leaf')
        if(value%kind==1)then
          call model%set_min_samples_leaf(value%as_real())
        else
          call model%set_min_samples_leaf(value%as_integer())
        end if
      case('random_state');model%random_state=value%as_integer()
      case('learning_rate');model%learning_rate=value%as_real()
      case('loss');model%loss=value%as_text()
      case('criterion');model%criterion=value%as_text()
      case('alpha');model%alpha=value%as_real()
      case('init_zero');model%init_zero=value%as_logical()
      case('min_samples_split')
        if(value%kind==1)then
          call model%set_min_samples_split(value%as_real())
        else
          call model%set_min_samples_split(value%as_integer())
        end if
      case('max_leaf_nodes')
        model%max_leaf_nodes=0
        if(value%kind/=5)model%max_leaf_nodes=value%as_integer()
      case('ccp_alpha');model%ccp_alpha=value%as_real()
      case('min_weight_fraction_leaf');model%min_weight_fraction_leaf=value%as_real()
      case('min_impurity_decrease');model%min_impurity_decrease=value%as_real()
      case('max_features')
        select case(value%kind)
        case(1);call model%set_max_features(value%as_real())
        case(5);call model%set_max_features(1._dp)
        case(4);call model%set_max_features(value%as_text())
        case default;call model%set_max_features(value%as_integer())
        end select
      case default;done=.false.
      end select
    type is(standard_scaler)
      select case(name)
      case('with_mean');model%with_mean=value%as_logical()
      case('with_std');model%with_std=value%as_logical()
      case default;done=.false.
      end select
    type is(minmax_scaler)
      select case(name)
      case('feature_range')
        bounds=value%as_real_vector()
        call require(size(bounds)==2,'search MinMaxScaler feature_range requires two values')
        model%feature_min=bounds(1);model%feature_max=bounds(2)
      case('clip');model%clip=value%as_logical()
      case default;done=.false.
      end select
    type is(robust_scaler)
      select case(name)
      case('quantile_range')
        bounds=value%as_real_vector()
        call require(size(bounds)==2,'search RobustScaler quantile_range requires two values')
        model%quantile_low=bounds(1);model%quantile_high=bounds(2)
      case('with_centering');model%with_centering=value%as_logical()
      case('with_scaling');model%with_scaling=value%as_logical()
      case('unit_variance');model%unit_variance=value%as_logical()
      case default;done=.false.
      end select
    type is(power_transformer)
      select case(name)
      case('method');model%method=value%as_text()
      case('standardize');model%standardize=value%as_logical()
      case default;done=.false.
      end select
    type is(quantile_transformer)
      select case(name)
      case('n_quantiles');model%n_quantiles=value%as_integer()
      case('output_distribution');model%output_distribution=value%as_text()
      case('ignore_implicit_zeros');model%ignore_implicit_zeros=value%as_logical()
      case('random_state');model%random_state=value%as_integer()
      case('subsample')
        if(value%kind==5)then
          model%subsample=0
        else
          model%subsample=value%as_integer()
          call require(model%subsample>0,'search QuantileTransformer subsample must be positive or None')
        end if
      case default;done=.false.
      end select
    type is(function_transformer)
      select case(name)
      case('validate');model%validate=value%as_logical()
      case('accept_sparse');model%accept_sparse=value%as_logical()
      case('check_inverse');model%check_inverse=value%as_logical()
      case('feature_names_out')
        if(value%kind==5)then
          model%feature_names_out='none'
        else
          call require(value%as_text()=='one-to-one','search FunctionTransformer feature_names_out must be one-to-one or None')
          model%feature_names_out='one-to-one'
        end if
      case default;done=.false.
      end select
    type is(pca)
      select case(name)
      case('n_components')
        select case(value%kind)
        case(1)
          model%dimension_mode='variance';model%variance_fraction=value%as_real()
        case(2)
          model%n_components=value%as_integer();model%dimension_mode='count'
          if(model%n_components==0)model%dimension_mode='zero'
        case(4)
          call require(value%as_text()=='mle','search PCA string n_components must be mle')
          model%dimension_mode='mle'
        case(5)
          model%dimension_mode='count';model%n_components=0
        case default
          call require(.false.,'search PCA n_components must be a count, fraction, mle or None')
        end select
      case('whiten');model%whiten=value%as_logical()
      case('svd_solver');model%svd_solver=value%as_text()
      case('tol');model%tol=value%as_real()
      case('n_oversamples');model%n_oversamples=value%as_integer()
      case('random_state');model%random_state=value%as_integer()
      case('power_iteration_normalizer');model%power_iteration_normalizer=value%as_text()
      case('iterated_power')
        if(value%kind==4)then
          call require(value%as_text()=='auto','search PCA string iterated_power must be auto')
          model%iterated_power=-1
        else
          model%iterated_power=value%as_integer()
        end if
      case default;done=.false.
      end select
    type is(truncated_svd)
      select case(name)
      case('n_components');model%n_components=value%as_integer()
      case('algorithm');model%algorithm=value%as_text()
      case('n_iter');model%n_iter=value%as_integer()
      case('n_oversamples');model%n_oversamples=value%as_integer()
      case('random_state');model%random_state=value%as_integer()
      case('tol');model%tol=value%as_real()
      case('power_iteration_normalizer');model%power_iteration_normalizer=value%as_text()
      case default;done=.false.
      end select
    class is(rfe)
      select case(name)
      case('n_features_to_select')
        select type(model)
        class is(rfecv)
          call require(.false.,'RFECV has no n_features_to_select parameter')
        end select
        if(value%kind==5)then
          call model%set_n_features_to_select(0)
        else if(value%kind==2)then
          call require(value%as_integer()>0,'search recursive feature count must be positive')
          call model%set_n_features_to_select(value%as_integer())
        else
          call model%set_n_features_to_select(value%as_real())
        endif
      case('step')
        if(value%kind==2)then
          call require(value%as_integer()>0,'search recursive step must be positive')
        else
          call require(ieee_is_finite(value%as_real()),'search recursive step must be finite')
          call require(value%as_real()>0.and.value%as_real()<1,'search real recursive step must lie in (0,1)')
        endif
        model%step=value%as_real()
      case('importance_getter')
        call require(any(value%as_text()==[character(24)::'auto','coef_','feature_importances_']), &
          'search recursive importance getter is unsupported')
        model%importance_getter=value%as_text();nullify(model%importance_function)
      case('min_features_to_select','cv','scoring')
        done=.false.
        select type(model)
        class is(rfecv)
          done=.true.
          if(name=='cv')then
            if(allocated(model%cv_splits))deallocate(model%cv_splits)
            model%cv=5
            if(value%kind/=5)model%cv=value%as_integer()
          else if(name=='scoring')then
            model%scoring='auto'
            if(value%kind/=5)model%scoring=value%as_text()
            nullify(model%score_function,model%matrix_score_function)
          else
            model%min_features_to_select=value%as_integer()
          endif
        end select
      case default;done=.false.
      end select
    type is(sequential_feature_selector)
      select case(name)
      case('n_features_to_select')
        if(value%kind==2)then
          call require(value%as_integer()>0,'search sequential feature count must be positive')
          call model%set_n_features_to_select(value%as_integer())
        else if(value%kind==1)then
          call model%set_n_features_to_select(value%as_real())
        else
          call require(value%as_text()=='auto','search sequential feature count text must be auto')
          call model%set_n_features_to_select(0)
        endif
      case('direction')
        call require(value%as_text()=='forward'.or.value%as_text()=='backward','unknown sequential selection direction')
        model%direction=value%as_text()
      case('tol')
        model%use_tol=value%kind/=5
        if(.not.model%use_tol)model%tol=0
        if(model%use_tol)model%tol=value%as_real()
      case('scoring')
        nullify(model%score_function)
        model%scoring='auto'
        if(value%kind/=5)then
          call require(known_scorer(value%as_text()),'unknown sequential selection scorer')
          model%scoring=value%as_text()
        endif
      case('cv')
        model%cv=5
        if(value%kind/=5)model%cv=value%as_integer()
        if(allocated(model%cv_splits))deallocate(model%cv_splits)
      case default;done=.false.
      end select
    type is(select_k_best)
      select case(name)
      case('k');model%k=value%as_integer()
      case default;done=.false.
      end select
    type is(variance_threshold)
      select case(name)
      case('threshold');model%threshold=value%as_real()
      case default;done=.false.
      end select
    type is(select_from_model)
      select case(name)
      case('threshold')
        if(value%kind==4) then
          model%threshold=value%as_text()
        else
          model%threshold='value';model%numeric_threshold=value%as_real()
        end if
      case('max_features');model%max_features=value%as_integer()
      case('norm_order');model%norm_order=value%as_real()
      case default;done=.false.
      end select
    type is(kernel_ridge)
      select case(name)
      case('alpha')
        if(value%kind==6)then
          model%alpha_values=value%as_real_vector()
        else
          model%alpha=value%as_real()
          if(allocated(model%alpha_values))deallocate(model%alpha_values)
        end if
      case('kernel');model%kernel=value%as_text()
      case('gamma');model%gamma=value%as_real()
      case('degree');model%degree=value%as_integer()
      case('coef0');model%coef0=value%as_real()
      case default;done=.false.
      end select
    type is(svr)
      select case(name)
      case('C');model%c=value%as_real()
      case('tol');model%tol=value%as_real()
      case('max_iter');model%max_iter=value%as_integer()
      case('kernel');model%kernel=value%as_text()
      case('degree');model%degree=value%as_integer()
      case('coef0');model%coef0=value%as_real()
      case('shrinking');model%shrinking=value%as_logical()
      case('epsilon');model%epsilon=value%as_real()
      case('gamma')
        if(value%kind==4)then
          model%gamma_rule=value%as_text();model%gamma=-1
        else
          model%gamma=value%as_real()
        end if
      case('gamma_rule');model%gamma_rule=value%as_text()
      case default;done=.false.
      end select
    type is(nu_svr)
      select case(name)
      case('C');model%c=value%as_real()
      case('tol');model%tol=value%as_real()
      case('max_iter');model%max_iter=value%as_integer()
      case('kernel');model%kernel=value%as_text()
      case('degree');model%degree=value%as_integer()
      case('coef0');model%coef0=value%as_real()
      case('shrinking');model%shrinking=value%as_logical()
      case('nu');model%nu=value%as_real()
      case('gamma')
        if(value%kind==4)then
          model%gamma_rule=value%as_text();model%gamma=-1
        else
          model%gamma=value%as_real()
        end if
      case('gamma_rule');model%gamma_rule=value%as_text()
      case default;done=.false.
      end select
    type is(linear_svr)
      select case(name)
      case('C');model%c=value%as_real()
      case('tol');model%tol=value%as_real()
      case('max_iter');model%max_iter=value%as_integer()
      case('epsilon');model%epsilon=value%as_real()
      case('fit_intercept');model%fit_intercept=value%as_logical()
      case('intercept_scaling');model%intercept_scaling=value%as_real()
      case('loss');model%loss=value%as_text()
      case('random_state');model%random_state=value%as_integer()
      case('dual')
        if(value%kind==3)then
          model%dual=merge('true ','false',value%as_logical())
        else
          model%dual=value%as_text()
        end if
      case default;done=.false.
      end select
    type is(linear_svc)
      select case(name)
      case('multi_class');model%multi_class=value%as_text()
      case('penalty');model%penalty=value%as_text()
      case('loss');model%loss=value%as_text()
      case('dual')
        if(value%kind==3)then
          model%dual=merge('true ','false',value%as_logical())
        else
          model%dual=value%as_text()
        end if
      case('random_state');model%random_state=value%as_integer()
      case('C');model%c=value%as_real()
      case('tol');model%tol=value%as_real()
      case('max_iter');model%max_iter=value%as_integer()
      case('fit_intercept');model%fit_intercept=value%as_logical()
      case('intercept_scaling');model%intercept_scaling=value%as_real()
      case default;done=.false.
      end select
    type is(nu_svc)
      select case(name)
      case('class_weight')
        if(value%kind==5)then
          call model%set_class_weight('none')
        else
          call model%set_class_weight(value%as_text())
        end if
      case('probability');model%probability=value%as_logical()
      case('random_state');model%random_state=value%as_integer()
      case('decision_function_shape');model%decision_function_shape=value%as_text()
      case('break_ties');model%break_ties=value%as_logical()
      case('shrinking');model%shrinking=value%as_logical()
      case('gamma_rule');model%gamma_rule=value%as_text()
      case('nu');model%nu=value%as_real()
      case('gamma')
        if(value%kind==4)then
          model%gamma_rule=value%as_text();model%gamma=-1
        else
          model%gamma=value%as_real()
        end if
      case('coef0');model%coef0=value%as_real()
      case('degree');model%degree=value%as_integer()
      case('kernel');model%kernel=value%as_text()
      case('tol');model%tol=value%as_real()
      case('max_iter');model%max_iter=value%as_integer()
      case default;done=.false.
      end select
    type is(svc)
      select case(name)
      case('class_weight')
        if(value%kind==5)then
          call model%set_class_weight('none')
        else
          call model%set_class_weight(value%as_text())
        end if
      case('probability');model%probability=value%as_logical()
      case('random_state');model%random_state=value%as_integer()
      case('decision_function_shape');model%decision_function_shape=value%as_text()
      case('break_ties');model%break_ties=value%as_logical()
      case('shrinking');model%shrinking=value%as_logical()
      case('gamma_rule');model%gamma_rule=value%as_text()
      case('C');model%c=value%as_real()
      case('gamma');model%gamma=value%as_real()
      case('coef0');model%coef0=value%as_real()
      case('degree');model%degree=value%as_integer()
      case('kernel');model%kernel=value%as_text()
      case('tol');model%tol=value%as_real()
      case('max_iter');model%max_iter=value%as_integer()
      case default;done=.false.
      end select
    class default
      done=.false.
    end select
    call require(done,'unsupported native search parameter: '//name)
  end subroutine
  subroutine set_search_params(model,parameters)
    class(*), intent(inout) :: model
    type(parameter_set), intent(in) :: parameters
    integer :: i,j,depth,maximum,pass
    integer,allocatable::depths(:)
    logical,allocatable::skip(:)
    if(.not.allocated(parameters%items)) return
    allocate(depths(size(parameters%items)),skip(size(parameters%items)))
    maximum=0;skip=.false.
    do i=1,size(parameters%items)
      call require(allocated(parameters%items(i)%name),'search parameter name is unallocated')
      depth=0;j=1
      do
        pass=index(parameters%items(i)%name(j:),'__');if(pass==0)exit
        depth=depth+1;j=j+pass+1
      enddo
      depths(i)=depth;maximum=max(maximum,depth)
    enddo
    ! sklearn groups nested set_params after assigning replacement parents.
    do depth=0,maximum
      do i=1,size(parameters%items)
        if(depths(i)/=depth.or.skip(i))cycle
        call set_parameter(model,parameters%items(i)%name,parameters%items(i)%value, &
          batch=parameters,origin=parameters%items(i)%name,consumed=skip)
      enddo
    end do
  end subroutine
  subroutine fit_search_native(model,x,yr,yi,sample_weight)
    class(*), intent(inout) :: model
    real(dp), intent(in) :: x(:,:)
    real(dp), optional, intent(in) :: yr(:),sample_weight(:)
    integer, optional, intent(in) :: yi(:)
    real(dp) :: w(size(x,1))
    if(manifold_fit_supported(model))then
      block
        type(composition_matrix)::input,discard
        input%dense=x;discard=fit_manifold_storage(model,input,.false.,sample_weight)
      end block
      return
    end if
    if(kmeans_supported(model))then
      call fit_kmeans_model(model,x,sample_weight);return
    end if
    if(covariance_leaf(model))then
      block
        type(composition_matrix)::input
        input%dense=x;call fit_covariance_storage(model,input,sample_weight)
      end block
      return
    end if
    if(outlier_leaf(model))then
      block
        type(composition_matrix)::input
        input%dense=x;call fit_outlier_storage(model,input,sample_weight)
      end block
      return
    end if
    select type(model)
    type is(frozen_estimator)
      call model%fit();return
    type is(iterative_imputer)
      call require(.not.present(sample_weight),'IterativeImputer fit weights require metadata routing')
      call model%fit(x);return
    class is(rfe)
      call require(present(yr).or.present(yi),'recursive selector requires a vector target')
      if(present(yi))then
        call model%fit(x,yi,sample_weight=sample_weight)
      else
        call model%fit(x,yr,sample_weight=sample_weight)
      endif
      return
    type is(sequential_feature_selector)
      call require(.not.present(sample_weight),'SequentialFeatureSelector fit weights require metadata routing')
      call require(present(yr).or.present(yi),'sequential selection requires a vector target')
      call require(allocated(model%estimator),'SequentialFeatureSelector estimator is unallocated')
      if(present(yi))then
        call model%fit(x,yi)
      else
        call model%fit(x,yr)
      endif
      return
    type is(spectral_clustering)
      call require(.not.present(sample_weight),'SpectralClustering fit does not accept sample_weight')
      call model%fit(x);return
    type is(affinity_propagation)
      call require(.not.present(sample_weight),'AffinityPropagation fit does not accept sample_weight')
      call model%fit(x);return
    type is(mean_shift)
      call require(.not.present(sample_weight),'MeanShift fit does not accept sample_weight')
      call model%fit(x);return
    type is(agglomerative_clustering)
      call require(.not.present(sample_weight),'AgglomerativeClustering fit does not accept sample_weight')
      call model%fit(x);return
    type is(feature_agglomeration)
      call require(.not.present(sample_weight),'FeatureAgglomeration fit does not accept sample_weight')
      call model%fit(x);return
    type is(hdbscan)
      call require(.not.present(sample_weight),'HDBSCAN fit does not accept sample_weight')
      call model%fit(x);return
    type is(optics)
      call require(.not.present(sample_weight),'OPTICS fit does not accept sample_weight')
      call model%fit(x);return
    type is(dbscan)
      call model%fit(x,sample_weight);return
    type is(random_trees_embedding)
      call model%fit(x,sample_weight);return
    type is(kernel_density)
      call model%fit(x,sample_weight);return
    type is(gaussian_mixture)
      call require(.not.present(sample_weight),'mixture fit does not accept sample_weight')
      call model%fit(x);return
    type is(bayesian_gaussian_mixture)
      call require(.not.present(sample_weight),'mixture fit does not accept sample_weight')
      call model%fit(x);return
    type is(pipeline)
      if(.not.present(yr).and..not.present(yi))then
        call model%fit(x,sample_weight=sample_weight);return
      end if
    class default
      if(composition_supported(model))then
        call require(.not.present(sample_weight),'native transformer fit does not accept sample_weight')
        call composition_fit(model,x);return
      end if
    end select
    call require(present(yr).or.present(yi),'native estimator fitting requires targets')
    if(present(yi)) then
      select type(model)
      type is(bagging_classifier);call model%fit(x,yi,sample_weight=sample_weight)
      type is(mlp_classifier)
        call require(.not.present(sample_weight),'MLP fit has no sample_weight in sklearn 1.6.1')
        call model%fit(x,yi)
      type is(pipeline)
        call model%fit(x,yi,sample_weight)
      class is(random_forest_classifier)
        call model%fit(x,yi,sample_weight)
      type is(gradient_boosting_classifier)
        call model%fit(x,yi,sample_weight)
      class default
        call train_classifier(model,x,yi,sample_weight)
      end select
    else
      call require(present(yr),'search fitting requires a target')
      select type(model)
      type is(bagging_regressor);call model%fit(x,yr,sample_weight=sample_weight)
      type is(mlp_regressor)
        call require(.not.present(sample_weight),'MLP fit has no sample_weight in sklearn 1.6.1')
        call model%fit(x,yr)
      type is(pipeline)
        call model%fit(x,yr,sample_weight)
      type is(transformed_target_regressor)
        call model%fit(x,yr,sample_weight)
      type is(gaussian_process_regressor)
        call require(.not.present(sample_weight),'GPR fit does not accept sample_weight')
        call model%fit(x,yr)
      class is(elastic_net_cv)
        call model%fit(x,yr,sample_weight)
      type is(linear_regression)
        w=1;if(present(sample_weight)) w=sample_weight
        call weighted_linear(model,x,yr,w,0._dp)
      type is(ridge)
        w=1;if(present(sample_weight)) w=sample_weight
        call weighted_linear(model,x,yr,w,model%alpha)
      class is(random_forest_regressor)
        call model%fit(x,yr,sample_weight)
      type is(gradient_boosting_regressor)
        call model%fit(x,yr,sample_weight)
      class default
        call train_regressor(model,x,yr,sample_weight)
      end select
    end if
  end subroutine
  function search_regression(model,x) result(y)
    class(*), intent(in) :: model
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: y(:)
    if(outlier_leaf(model))then
      block
        type(composition_matrix)::input
        input%dense=x;y=outlier_response(model,input,'predict')
      end block
      return
    end if
    if(kmeans_supported(model))then
      y=real(predict_kmeans_model(model,x),dp);return
    end if
    select type(model)
    type is(affinity_propagation);y=real(model%predict(x),dp)
    type is(mean_shift);y=real(model%predict(x),dp)
    type is(birch);y=real(model%predict(x),dp)
    type is(gaussian_mixture);y=real(model%predict(x),dp)
    type is(bayesian_gaussian_mixture);y=real(model%predict(x),dp)
    type is(bagging_regressor);y=model%predict(x)
    type is(mlp_regressor);y=model%predict(x)
    type is(gaussian_process_regressor);y=model%predict(x)
    class is(rfe);y=model%predict(x)
    type is(frozen_estimator);y=model%predict(x)
    type is(pipeline);y=model%predict(x)
    type is(transformed_target_regressor);y=model%predict(x)
    class is(random_forest_regressor);y=model%predict(x)
    type is(gradient_boosting_regressor);y=model%predict(x)
    class default;y=regression(model,x)
    end select
  end function
  function search_labels(model,x) result(y)
    class(*), intent(in) :: model
    real(dp), intent(in) :: x(:,:)
    integer, allocatable :: y(:)
    if(outlier_leaf(model))then
      block
        type(composition_matrix)::input
        input%dense=x;y=int(outlier_response(model,input,'predict'))
      end block
      return
    end if
    if(kmeans_supported(model))then
      y=predict_kmeans_model(model,x);return
    end if
    select type(model)
    type is(affinity_propagation);y=model%predict(x)
    type is(mean_shift);y=model%predict(x)
    type is(birch);y=model%predict(x)
    type is(gaussian_mixture);y=model%predict(x)
    type is(bayesian_gaussian_mixture);y=model%predict(x)
    type is(bagging_classifier);y=model%predict(x)
    type is(mlp_classifier);y=model%predict(x)
    class is(rfe);y=model%predict_classes(x)
    type is(frozen_estimator);y=model%predict_class(x)
    type is(pipeline);y=model%predict_class(x)
    class is(random_forest_classifier);y=model%predict(x)
    type is(gradient_boosting_classifier);y=model%predict(x)
    class default;y=labels(model,x)
    end select
  end function
  function search_probabilities(model,x) result(y)
    class(*), intent(in) :: model
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: y(:,:)
    select type(model)
    type is(gaussian_mixture);y=model%predict_proba(x)
    type is(bayesian_gaussian_mixture);y=model%predict_proba(x)
    type is(bagging_classifier);y=model%predict_proba(x)
    type is(mlp_classifier);y=model%predict_proba(x)
    class is(rfe);y=model%predict_proba(x)
    type is(frozen_estimator);y=model%predict_proba(x)
    type is(pipeline);y=model%predict_proba(x)
    class is(random_forest_classifier);y=model%predict_proba(x)
    type is(gradient_boosting_classifier);y=model%predict_proba(x)
    class default;y=probabilities(model,x)
    end select
  end function
  function search_decisions(model,x) result(y)
    class(*), intent(in) :: model
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: y(:,:)
    if(outlier_leaf(model))then
      block
        type(composition_matrix)::input
        input%dense=x;y=reshape(outlier_response(model,input,'decision_function'),[size(x,1),1])
      end block
      return
    end if
    select type(model)
    type is(bagging_classifier);y=model%decision_function(x)
    class is(rfe);y=model%decision_function(x)
    type is(frozen_estimator);y=model%decision_function(x)
    type is(pipeline);y=model%decision_function(x)
    type is(gradient_boosting_classifier);y=model%decision_function(x)
    class default;y=decisions(model,x)
    end select
  end function
  recursive function search_classes(model) result(classes)
    class(*), intent(in) :: model
    integer, allocatable :: classes(:)
    select type(model)
    type is(bagging_classifier);classes=model%classes_
    type is(mlp_classifier);classes=model%classes_
    class is(rfe);classes=recursive_classes(model)
    type is(frozen_estimator);classes=model%get_classes()
    type is(pipeline);classes=model%bridge_classes()
    class is(random_forest_classifier);classes=model%classes_
    type is(gradient_boosting_classifier);classes=model%classes_
    class default;classes=base_classes(model)
    end select
  end function
  recursive logical function has_decision(model) result(available)
    class(*), intent(in) :: model
    if(outlier_leaf(model))then
      available=outlier_method_supported(model,'decision_function');return
    end if
    select type(model)
    type is(bagging_classifier);available=bagging_has_decision(model)
    class is(rfe);available=recursive_method(model,'decision_function')
    type is(frozen_estimator);available=model%has_method('decision_function')
    type is(pipeline);available=has_decision(model%steps(size(model%steps))%model)
    type is(gradient_boosting_classifier);available=.true.
    class default;available=base_decision(model)
    end select
  end function
  function integral_target(y) result(labels_)
    real(dp),intent(in)::y(:)
    integer,allocatable::labels_(:)
    call require(all(ieee_is_finite(y)),'classification target must be finite')
    call require(all(y>=-real(huge(1),dp)).and.all(y<=real(huge(1),dp)), &
      'classification target outside native integer range')
    call require(all(y==anint(y)),'classification scorer requires integral labels')
    labels_=int(y)
  end function
  real(dp) function native_search_score(model,x,scoring,yr,yi) result(value)
    class(*),intent(in)::model
    real(dp),intent(in)::x(:,:)
    character(*),intent(in)::scoring
    real(dp),optional,intent(in)::yr(:)
    integer,optional,intent(in)::yi(:)
    value=native_scorer_score(model,x,scoring,yr,yi)
  end function
  real(dp)function clustering_scorer_score(model,x,scoring,y,sample_weight)result(value)
    class(*),intent(in)::model,y(..)
    real(dp),intent(in)::x(:,:)
    character(*),intent(in)::scoring
    real(dp),optional,intent(in)::sample_weight(:)
    real(dp),allocatable::prediction(:)
    integer,allocatable::predicted(:)
    if(search_classifier(model))then
      predicted=search_labels(model,x)
      value=named_clustering_score(scoring,y,predicted,sample_weight)
    else
      prediction=search_regression(model,x)
      value=named_clustering_score(scoring,y,prediction,sample_weight)
    endif
  end function
  real(dp) function native_scorer_score(model,x,scoring,yr,yi,sample_weight) result(value)
    class(*),intent(in)::model
    real(dp),intent(in)::x(:,:)
    character(*),intent(in)::scoring
    real(dp),optional,intent(in)::yr(:),sample_weight(:)
    integer,optional,intent(in)::yi(:)
    real(dp),allocatable::target(:),prediction(:),prob(:,:),response(:,:)
    integer,allocatable::observed(:),predicted(:),classes(:)
    integer::positive
    character(8)::method,average
    type(composition_matrix)::input
    call require(scoring/='auto'.or..not.outlier_supported(model).or.outlier_score_supported(model),'outlier estimator has no default score')
    value=0
    if(scoring=='auto'.and.kmeans_supported(model))then
      value=score_kmeans_model(model,x,sample_weight);return
    end if
    if(scoring=='auto'.and.unsupervised_score_supported(model))then
      input%dense=x;value=model_unsupervised_score(model,input,sample_weight);return
    end if
    call require(present(yr).neqv.present(yi),'search scoring requires exactly one target')
    if(scoring=='auto'.and.outlier_score_supported(model))then
      predicted=search_labels(model,x)
      if(present(yi))then
        value=accuracy_score(yi,predicted,sample_weight=sample_weight)
      else
        value=accuracy_score(yr,predicted,sample_weight=sample_weight)
      end if
      return
    end if
    if(scoring=='auto') then
      call require(.not.present(sample_weight),'auto scoring weights are not bound')
      select type(model)
      class is(rfe)
        if(present(yi))then
          value=model%score(x,yi)
        else
          value=model%score(x,yr)
        endif
        return
      type is(pipeline)
        if(present(yi))then
          value=model%score(x,yi)
        else
          value=model%score(x,yr)
        endif
        return
      end select
      if(present(yi)) then
        predicted=search_labels(model,x);value=accuracy_score(yi,predicted);return
      end if
      select type(model)
      type is(transformed_target_regressor);value=model%score(x,yr);return
      class is(tweedie_regressor);value=model%score(x,yr);return
      end select
      prediction=search_regression(model,x);value=regression_score(yr,prediction,context='search');return
    end if
    call require(known_scorer(scoring),'unsupported native named scorer')
    if(is_clustering_scorer(scoring))then
      if(present(yr))then
        value=clustering_scorer_score(model,x,scoring,yr,sample_weight)
      else
        value=clustering_scorer_score(model,x,scoring,yi,sample_weight)
      endif
      return
    endif
    if(is_regression_scorer(scoring)) then
      if(present(yr)) then
        target=yr
      else
        target=real(yi,dp)
      end if
      if(search_classifier(model)) then
        predicted=search_labels(model,x);prediction=real(predicted,dp)
      else
        prediction=search_regression(model,x)
      end if
      value=named_regression_score(scoring,target,prediction,sample_weight);return
    end if
    if(present(yi)) then
      observed=yi
    else
      observed=integral_target(yr)
    end if
    if(outlier_supported(model).and.any(scoring==[character(24)::'roc_auc','average_precision']))then
      response=search_decisions(model,x)
      if(scoring=='roc_auc')then
        value=roc_auc_score(observed,response(:,1),sample_weight=sample_weight)
      else
        value=average_precision_score(observed,response(:,1),sample_weight=sample_weight)
      end if
      return
    end if
    select case(scoring)
    case('neg_log_loss','roc_auc','average_precision','neg_brier_score','roc_auc_ovo', &
      'roc_auc_ovo_weighted','roc_auc_ovr','roc_auc_ovr_weighted','top_k_accuracy')
      call require(search_classifier(model),'probability/decision scorer requires a classifier')
      classes=search_classes(model)
      call require(size(classes)>=1,'response scorer requires fitted classes')
      positive=classes(size(classes))
      if(scoring=='average_precision') then
        positive=1;call require(any(classes==1),'average_precision requires fitted positive label 1')
      end if
      if(scoring=='roc_auc'.or.scoring=='average_precision'.or.scoring=='top_k_accuracy') then
        if(scoring=='roc_auc') &
          call require(size(classes)<=2,'binary response scorer requires binary fitted classes')
        if(has_decision(model)) then
          response=search_decisions(model,x)
          if(size(classes)==2.and.positive==classes(1)) response=-response
        else
          prob=search_probabilities(model,x)
          if(size(classes)<=2) call require(size(prob,2)>=2, &
            'binary probability response requires two columns')
          if(size(classes)<=2) then
            response=prob(:,label_index(classes,positive):label_index(classes,positive))
          else
            response=prob
          end if
        end if
        if(scoring=='top_k_accuracy') then
          if(size(classes)<=2) then
            value=top_k_accuracy_score(observed,response(:,1),sample_weight=sample_weight)
          else
            value=top_k_accuracy_score(observed,response,sample_weight=sample_weight)
          end if
        else if(scoring=='roc_auc') then
          value=roc_auc_score(observed,response(:,1),sample_weight=sample_weight)
        else
          if(size(classes)<=2)then
            value=average_precision_score(observed,response(:,1),pos_label=positive,sample_weight=sample_weight)
          else
            value=average_precision_score(observed,response,pos_label=positive,sample_weight=sample_weight)
          end if
        end if
      else
        prob=search_probabilities(model,x)
        if(size(classes)<=2) call require(size(prob,2)>=2, &
          'binary probability response requires two columns')
        if(index(scoring,'roc_auc_')==1) then
          method='ovr';if(index(scoring,'ovo')>0) method='ovo'
          average='macro';if(index(scoring,'weighted')>0) average='weighted'
          if(size(classes)<=2) then
            ! Source compresses binary probabilities before calling the metric;
            ! multi_class/average kwargs then have no effect, even for ovo.
            value=roc_auc_score(observed,prob(:,size(classes)),sample_weight=sample_weight)
          else
            value=roc_auc_score(observed,prob,average=trim(average),multi_class=trim(method), &
              sample_weight=sample_weight)
          end if
        else if(scoring=='neg_brier_score') then
          call require(size(classes)<=2,'neg_brier_score requires binary classification')
          value=-brier_score_loss(observed,prob(:,size(classes)),sample_weight=sample_weight)
        else if(size(classes)<=2) then
          value=-log_loss(observed,prob(:,size(classes)),sample_weight=sample_weight)
        else
          value=-log_loss(observed,prob,sample_weight=sample_weight)
        end if
      end if
    case default
      if(search_classifier(model)) then
        predicted=search_labels(model,x)
      else
        prediction=search_regression(model,x);predicted=integral_target(prediction)
      end if
      value=named_label_score(scoring,observed,predicted,sample_weight)
    end select
  end function
end module
