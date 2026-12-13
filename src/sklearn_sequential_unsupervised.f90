! Target-optional SFS estimator bridges: sklearn 1.6.1 _sequential.py.
! Original cycle-free typed dispatch is MIT; upstream BSD notices retained.
module sklearn_sequential_unsupervised
  use sklearn_common,only:dp,require
  use sklearn_feature_storage,only:composition_matrix
  use sklearn_response_storage,only:matrix_prediction
  use sklearn_kmeans_composition,only:kmeans_supported,reset_kmeans_fit,fit_kmeans_storage,score_kmeans_storage,labels_kmeans_storage
  use sklearn_mixture,only:gaussian_mixture,bayesian_gaussian_mixture
  use sklearn_mixture_search,only:reset_mixture_fit
  use sklearn_density,only:kernel_density
  use sklearn_decomposition,only:pca,factor_analysis
  use sklearn_covariance,only:empirical_covariance,graphical_lasso,graphical_lasso_cv
  use sklearn_robust_covariance,only:min_cov_det
  use sklearn_transformer_protocol,only:dense_transformer
  use sklearn_named_metrics,only:is_clustering_scorer,named_clustering_score,is_regression_scorer,named_regression_score,named_label_score
  use sklearn_classifier_response_scoring,only:is_classifier_response_scorer
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_is_finite
  implicit none
  private
  public::selection_unsupervised_supported,selection_unsupervised_fit,selection_unsupervised_score,selection_unsupervised_score_mutable
contains
  subroutine reset_plain_clone(model)
    class(*),intent(inout)::model
    select type(model)
    type is(kernel_density)
      block
        type(kernel_density)::fresh
        fresh%bandwidth=model%bandwidth;fresh%bandwidth_rule=model%bandwidth_rule
        fresh%kernel=model%kernel;fresh%metric=model%metric;fresh%p=model%p
        fresh%algorithm=model%algorithm;fresh%leaf_size=model%leaf_size
        fresh%atol=model%atol;fresh%rtol=model%rtol;fresh%breadth_first=model%breadth_first
        if(allocated(model%metric_weights))fresh%metric_weights=model%metric_weights
        model=fresh
      end block
    type is(pca)
      block
        type(pca)::fresh
        fresh%n_components=model%n_components;fresh%dimension_mode=model%dimension_mode
        fresh%svd_solver=model%svd_solver;fresh%power_iteration_normalizer=model%power_iteration_normalizer
        fresh%iterated_power=model%iterated_power;fresh%n_oversamples=model%n_oversamples
        fresh%random_state=model%random_state;fresh%variance_fraction=model%variance_fraction
        fresh%tol=model%tol;fresh%whiten=model%whiten;model=fresh
      end block
    type is(factor_analysis)
      block
        type(factor_analysis)::fresh
        fresh%n_components=model%n_components;fresh%max_iter=model%max_iter;fresh%tol=model%tol
        fresh%rotation=model%rotation;fresh%svd_method=model%svd_method
        fresh%iterated_power=model%iterated_power;fresh%random_state=model%random_state
        if(allocated(model%noise_variance_init))fresh%noise_variance_init=model%noise_variance_init
        model=fresh
      end block
    type is(min_cov_det)
      block
        type(min_cov_det)::fresh
        fresh%assume_centered=model%assume_centered;fresh%store_precision=model%store_precision
        fresh%support_fraction=model%support_fraction;fresh%random_state=model%random_state;model=fresh
      end block
    end select
  end subroutine
  logical function selection_unsupervised_supported(model)result(ok)
    class(*),intent(in)::model
    ok=kmeans_supported(model)
    select type(model)
    type is(gaussian_mixture);ok=.true.
    type is(bayesian_gaussian_mixture);ok=.true.
    type is(kernel_density);ok=.true.
    type is(pca);ok=.true.
    type is(factor_analysis);ok=.true.
    class is(empirical_covariance);ok=.true.
    type is(min_cov_det);ok=.true.
    class is(dense_transformer);ok=model%bridge_kind()==0
    end select
  end function
  recursive subroutine selection_unsupervised_fit(model,x,sample_weight)
    class(*),intent(inout)::model
    type(composition_matrix),intent(in)::x
    real(dp),optional,intent(in)::sample_weight(:)
    logical::handled
    call reset_plain_clone(model)
    if(kmeans_supported(model))then
      call reset_kmeans_fit(model,handled);call fit_kmeans_storage(model,x,sample_weight);return
    endif
    select type(model)
    class is(dense_transformer)
      call model%bridge_reset();call model%bridge_fit_unsupervised(x,sample_weight);return
    type is(pca)
      call require(.not.present(sample_weight),'SFS PCA does not accept fitting weights')
      if(allocated(x%dense))then
        call model%fit(x%dense)
      else
        call model%fit(x%sparse)
      endif
      return
    end select
    call require(allocated(x%dense),'SFS unsupervised estimator requires dense features')
    select type(model)
    type is(kernel_density)
      call model%fit(x%dense,sample_weight);return
    end select
    call require(.not.present(sample_weight),'SFS unsupervised estimator does not accept fitting weights')
    call reset_mixture_fit(model,handled)
    select type(model)
    type is(gaussian_mixture);call model%fit(x%dense)
    type is(bayesian_gaussian_mixture);call model%fit(x%dense)
    type is(factor_analysis);call model%fit(x%dense)
    class is(empirical_covariance);call model%fit(x%dense)
    type is(min_cov_det);call model%fit(x%dense)
    class default;call require(.false.,'unsupported SFS unsupervised estimator')
    end select
  end subroutine
  recursive real(dp)function selection_unsupervised_score_mutable(model,name,x,yr,yi,ym,sample_weight)result(value)
    class(*),intent(inout)::model
    character(*),intent(in)::name
    type(composition_matrix),intent(in)::x
    real(dp),optional,intent(in)::yr(:),ym(:,:),sample_weight(:)
    integer,optional,intent(in)::yi(:)
    type(matrix_prediction)::prediction
    real(dp),allocatable::target(:)
    select type(model)
    class is(dense_transformer)
      value=ieee_value(0._dp,ieee_quiet_nan)
      if(name=='auto')then
        call require(model%bridge_supports('score'),'SFS estimator has no default score method')
        value=model%bridge_score_mutable(x,sample_weight=sample_weight);return
      endif
      ! Source scorer failures become NaN fold scores, preserving first-candidate ties.
      if(.not.present(yr).and..not.present(yi).and..not.present(ym))return
      if(is_classifier_response_scorer(name))return
      if(.not.model%bridge_supports('predict'))return
      if(present(yr))then
        target=yr
      else if(present(yi))then
        target=real(yi,dp)
      else
        if(size(ym,2)/=1)return
        target=ym(:,1)
      endif
      if(.not.all(ieee_is_finite(target)))return
      prediction=model%bridge_response_mutable(x,'predict')
      if(.not.allocated(prediction%values))return
      if(size(prediction%values,2)/=1)return
      if(is_clustering_scorer(name))then
        if(present(ym).or.present(sample_weight))return
        value=named_clustering_score(name,target,prediction%values(:,1));return
      endif
      if(is_regression_scorer(name))then
        value=named_regression_score(name,target,prediction%values(:,1),sample_weight)
      else
        if(any(target/=anint(target)))return
        value=named_label_score(name,int(target),int(prediction%values(:,1)),sample_weight)
      endif
    class default
      value=selection_unsupervised_score(model,name,x,yr,yi,ym,sample_weight)
    end select
  end function
  real(dp)function selection_unsupervised_score(model,name,x,yr,yi,ym,sample_weight)result(value)
    class(*),intent(in)::model
    character(*),intent(in)::name
    type(composition_matrix),intent(in)::x
    real(dp),optional,intent(in)::yr(:),ym(:,:),sample_weight(:)
    integer,optional,intent(in)::yi(:)
    integer,allocatable::prediction(:),labels(:)
    real(dp),allocatable::response(:)
    value=ieee_value(0._dp,ieee_quiet_nan)
    if(name/='auto')then
      ! Source converts missing-target / missing-predict scorer failures to
      ! NaN fold scores. The outer SFS loop preserves its first-candidate rule.
      if(.not.present(yr).and..not.present(yi).and..not.present(ym))return
      if(is_classifier_response_scorer(name))return
      if(kmeans_supported(model))then
        prediction=labels_kmeans_storage(model,x)
      else
        select type(model)
        type is(gaussian_mixture);prediction=model%predict(x%dense)
        type is(bayesian_gaussian_mixture);prediction=model%predict(x%dense)
        class default;return
        end select
      endif
      if(present(yr))then
        response=yr
      else if(present(yi))then
        response=real(yi,dp)
      else
        if(size(ym,2)/=1)return
        response=ym(:,1)
      endif
      if(.not.all(ieee_is_finite(response)))return
      if(is_clustering_scorer(name))then
        if(present(ym).or.present(sample_weight))return
        value=named_clustering_score(name,response,prediction);return
      endif
      if(is_regression_scorer(name))then
        value=named_regression_score(name,response,real(prediction,dp),sample_weight);return
      endif
      if(any(response/=anint(response)))return
      labels=int(response);value=named_label_score(name,labels,prediction,sample_weight);return
    endif
    if(kmeans_supported(model))then
      value=score_kmeans_storage(model,x,sample_weight);return
    endif
    select type(model)
    class is(dense_transformer)
      call require(model%bridge_supports('score'),'SFS estimator has no default score method')
      value=model%bridge_weighted_score_storage(x,sample_weight);return
    end select
    call require(.not.present(sample_weight),'SFS unsupervised default score does not accept scoring weights')
    select type(model)
    type is(gaussian_mixture);value=model%score(x%dense)
    type is(bayesian_gaussian_mixture);value=model%score(x%dense)
    type is(kernel_density);value=model%score(x%dense)
    type is(pca)
      if(allocated(x%dense))then
        value=model%score(x%dense)
      else
        ! Native PCA's current likelihood primitive is dense. Fitting keeps
        ! sparse storage; this explicit score adapter materializes test rows.
        value=model%score(x%sparse%to_dense())
      endif
    type is(factor_analysis);value=model%score(x%dense)
    class is(empirical_covariance);value=model%score(x%dense)
    type is(min_cov_det);value=model%score(x%dense)
    class default;call require(.false.,'unsupported SFS unsupervised score')
    end select
  end function
end module
