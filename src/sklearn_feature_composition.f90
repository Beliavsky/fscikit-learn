! Dense composition contracts: sklearn 1.6.1 compose/_column_transformer.py
! and pipeline.py. BSD-3-Clause attribution: THIRD_PARTY_NOTICES.md.
module sklearn_feature_composition
  use sklearn_theil_search,only:reset_theil_fit
  use sklearn_dummy_search,only:reset_dummy_fit,set_dummy_parameter
  use sklearn_covariance_bridge
  use sklearn_outlier_bridge,only:outlier_leaf,outlier_method_supported,outlier_response,reset_outlier
  use sklearn_embedding_composition,only:embedding_supported,embedding_fit_map,embedding_map,embedding_names,reset_embedding
  use sklearn_cluster,only:feature_agglomeration
  use sklearn_density,only:kernel_density
  use sklearn_knn_search,only:reset_knn_fit
  use sklearn_radius_search,only:reset_radius_fit
  use sklearn_imputer_estimators,only:imputer_estimator_supported,clone_imputer_estimator
  use sklearn_sgd_clone,only:reset_sgd_fit
  use sklearn_mlp_adapters,only:reset_mlp_fit
  use sklearn_iterative_impute,only:iterative_imputer
  use sklearn_iterative_composition,only:iterative_supported,fit_iterative_map,map_iterative_readonly,iterative_feature_names
  use sklearn_impute_search,only:reset_imputer_fit
  use sklearn_kernel_composition,only:kernel_feature_supported,kernel_feature_fit,kernel_feature_map,kernel_feature_fit_map,kernel_feature_names,reset_kernel_feature
  use sklearn_manifold_composition,only:reset_manifold_fit
  use sklearn_transductive_composition,only:reset_transductive_fit
  use sklearn_kmeans_composition
  use sklearn_sparse_indexing,only:csr_columns
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_feature_storage,only:composition_matrix,composition_validate
  use sklearn_libsvm_sparse,only:svm_sorted
  use sklearn_numpy_ordering,only:numpy_argsort
  use,intrinsic::iso_fortran_env,only:int64
  use sklearn_transformer_protocol, only: dense_transformer
  use sklearn_common, only: dp,require
  use sklearn_feature_extraction, only: feature_string
  use sklearn_function_transformer, only: function_transformer
  use sklearn_preprocessing, only: standard_scaler,minmax_scaler,maxabs_scaler,robust_scaler,simple_imputer, &
    one_hot_encoder,ordinal_encoder,knn_imputer,missing_indicator,power_transformer,quantile_transformer, &
    kbins_discretizer,spline_transformer
  use sklearn_mixture,only:gaussian_mixture,bayesian_gaussian_mixture
  use sklearn_locally_linear,only:locally_linear_embedding
  use sklearn_manifold,only:isomap
  use sklearn_decomposition, only: pca,truncated_svd,fast_ica,factor_analysis,kernel_pca, &
    incremental_pca,nmf,mini_batch_nmf,latent_dirichlet_allocation, &
    sparse_pca,mini_batch_sparse_pca,dictionary_learning,mini_batch_dictionary_learning,sparse_coder
  use sklearn_feature_selection, only: variance_threshold
  use sklearn_ieee_math, only: ieee_product,ieee_difference
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite,ieee_is_nan,ieee_is_negative
  implicit none
  private
  public :: column_transformer,feature_union,transformer_branch,column_selector,sparse_column_selector,feature_name_formatter,composition_matrix
  ! Internal adapters shared with sequential pipelines, not facade algorithms.
  public :: supported,fit_model,fit_transform_model,transform_model,model_names,input_names,integer_text,real_text
  public::unsupervised_score_supported,score_samples_supported,model_unsupervised_score,model_score_samples
  public::clone_model,mutable_transform_model
  public::reset_composition_fit
  public::mixed_fit_model,mixed_transform_model,sparse_fit_model,sparse_transform_model,sparse_fit_map
  abstract interface
    function feature_name_formatter(transformer_name,feature_name) result(name)
      character(*), intent(in) :: transformer_name,feature_name
      character(:), allocatable :: name
    end function
    subroutine column_selector(x,feature_names,indices)
      import dp,feature_string
      real(dp), intent(in) :: x(:,:)
      type(feature_string), intent(in) :: feature_names(:)
      integer, allocatable, intent(out) :: indices(:)
    end subroutine
    subroutine sparse_column_selector(x,feature_names,indices)
      import csr_matrix,feature_string
      type(csr_matrix),intent(in)::x
      type(feature_string),intent(in)::feature_names(:)
      integer,allocatable,intent(out)::indices(:)
    end subroutine
  end interface
  type :: transformer_branch
    character(:), allocatable :: name
    character(16) :: action='transform'
    class(*), allocatable :: model
    integer, allocatable :: columns(:)
    logical, allocatable :: mask(:)
    type(feature_string), allocatable :: column_names(:)
    procedure(column_selector), pointer, nopass :: selector=>null()
    procedure(sparse_column_selector),pointer,nopass::selector_csr=>null()
    real(dp) :: weight=1
    integer :: output_start_=1,output_stop_=0
  end type
  type :: column_transformer
    type(transformer_branch), allocatable :: transformers(:),transformers_(:)
    type(transformer_branch) :: remainder=transformer_branch(action='drop')
    procedure(feature_name_formatter), pointer, nopass :: name_formatter=>null()
    type(feature_string), allocatable :: feature_names_in_(:)
    logical :: verbose_feature_names_out=.true.,sparse_output_=.false.
    real(dp)::sparse_threshold=.3_dp
    integer :: n_features_in_=0,n_features_out_=0
    logical, private :: fitted_=.false.
  contains
    procedure::is_fitted=>column_is_fitted
    procedure,private::mutable_dense=>column_mutable_dense,mutable_csr=>column_mutable_csr
    generic::transform_mixed_mutable=>mutable_dense,mutable_csr
    procedure::transform_mutable=>column_transform_mutable
    procedure,private::fit_dense=>column_fit,fit_csr=>column_fit_csr
    generic::fit=>fit_dense,fit_csr
    procedure,private::mixed_fit_dense=>column_mixed_fit_dense,mixed_fit_csr=>column_mixed_fit_csr
    generic::fit_transform_mixed=>mixed_fit_dense,mixed_fit_csr
    procedure,private::mixed_dense=>column_mixed_dense,mixed_csr=>column_mixed_csr
    generic::transform_mixed=>mixed_dense,mixed_csr
    procedure :: fit_transform=>column_fit_transform
    procedure :: transform=>column_transform
    procedure :: get_feature_names_out=>column_names
    procedure :: named_transformer_index=>column_named_index
    procedure :: output_indices=>column_output_indices
  end type
  type :: feature_union
    type(transformer_branch), allocatable :: transformer_list(:)
    type(feature_string), allocatable :: feature_names_in_(:)
    logical :: verbose_feature_names_out=.true.
    integer :: n_features_in_=0,n_features_out_=0
    logical, private :: fitted_=.false.
  contains
    procedure::is_fitted=>union_is_fitted
    procedure,private::mutable_dense=>union_mutable_dense,mutable_csr=>union_mutable_csr
    generic::transform_mixed_mutable=>mutable_dense,mutable_csr
    procedure::transform_mutable=>union_transform_mutable
    procedure,private::fit_dense=>union_fit,fit_csr=>union_fit_csr
    generic::fit=>fit_dense,fit_csr
    procedure,private::mixed_fit_dense=>union_mixed_fit_dense,mixed_fit_csr=>union_mixed_fit_csr
    generic::fit_transform_mixed=>mixed_fit_dense,mixed_fit_csr
    procedure,private::mixed_dense=>union_mixed_dense,mixed_csr=>union_mixed_csr
    generic::transform_mixed=>mixed_dense,mixed_csr
    procedure :: fit_transform=>union_fit_transform
    procedure :: transform=>union_transform
    procedure :: get_feature_names_out=>union_names
  end type
  type :: matrix_block
    real(dp), allocatable :: values(:,:)
  end type
contains
  logical function column_is_fitted(self)result(ok)
    class(column_transformer),intent(in)::self
    ok=self%fitted_
  end function
  logical function union_is_fitted(self)result(ok)
    class(feature_union),intent(in)::self
    ok=self%fitted_
  end function
  recursive logical function unsupervised_score_supported(model)result(ok)
    class(*),intent(in)::model
    ok=.false.
    if(covariance_leaf(model))then
      ok=.true.;return
    end if
    if(kmeans_supported(model))then
      ok=.true.;return
    end if
    select type(model)
    type is(kernel_density);ok=.true.
    type is(gaussian_mixture);ok=.true.
    type is(bayesian_gaussian_mixture);ok=.true.
    type is(pca);ok=.true.
    type is(factor_analysis);ok=.true.
    type is(latent_dirichlet_allocation);ok=.true.
    class is(dense_transformer);ok=model%bridge_supports('score_unsupervised')
    end select
  end function
  recursive logical function score_samples_supported(model)result(ok)
    class(*),intent(in)::model
    ok=.false.
    if(outlier_leaf(model))then
      ok=outlier_method_supported(model,'score_samples');return
    end if
    select type(model)
    type is(kernel_density);ok=.true.
    type is(gaussian_mixture);ok=.true.
    type is(bayesian_gaussian_mixture);ok=.true.
    type is(pca);ok=.true.
    type is(factor_analysis);ok=.true.
    class is(dense_transformer);ok=model%bridge_supports('score_samples')
    end select
  end function
  recursive real(dp)function model_unsupervised_score(model,x,sample_weight)result(value)
    class(*),intent(in)::model
    type(composition_matrix),intent(in)::x
    real(dp),optional,intent(in)::sample_weight(:)
    value=0
    if(covariance_leaf(model))then
      value=score_covariance_storage(model,x,sample_weight);return
    end if
    call require(unsupervised_score_supported(model),'estimator has no target-free score')
    if(kmeans_supported(model))then
      value=score_kmeans_storage(model,x,sample_weight);return
    end if
    select type(model)
    class is(dense_transformer)
      value=model%bridge_weighted_score_storage(x,sample_weight);return
    end select
    call require(.not.present(sample_weight),'target-free score does not accept sample_weight')
    select type(model)
    type is(kernel_density)
      call require(allocated(x%dense),'KernelDensity score requires dense input');value=model%score(x%dense)
    type is(gaussian_mixture)
      call require(allocated(x%dense),'mixture score requires dense input');value=model%score(x%dense)
    type is(bayesian_gaussian_mixture)
      call require(allocated(x%dense),'mixture score requires dense input');value=model%score(x%dense)
    type is(pca)
      call require(allocated(x%dense),'PCA score requires dense input');value=model%score(x%dense)
    type is(factor_analysis)
      call require(allocated(x%dense),'FactorAnalysis score requires dense input');value=model%score(x%dense)
    type is(latent_dirichlet_allocation)
      if(allocated(x%dense))then
        value=model%score(x%dense)
      else
        value=model%score(x%sparse)
      end if
    class is(dense_transformer)
      value=model%bridge_score_storage(x)
    end select
  end function
  recursive function model_score_samples(model,x)result(values)
    class(*),intent(in)::model
    type(composition_matrix),intent(in)::x
    real(dp),allocatable::values(:)
    call require(score_samples_supported(model),'estimator has no score_samples')
    if(outlier_leaf(model))then
      values=outlier_response(model,x,'score_samples');return
    end if
    select type(model)
    type is(kernel_density)
      call require(allocated(x%dense),'KernelDensity score_samples requires dense input');values=model%score_samples(x%dense)
    type is(gaussian_mixture)
      call require(allocated(x%dense),'mixture score_samples requires dense input');values=model%score_samples(x%dense)
    type is(bayesian_gaussian_mixture)
      call require(allocated(x%dense),'mixture score_samples requires dense input');values=model%score_samples(x%dense)
    type is(pca)
      call require(allocated(x%dense),'PCA score_samples requires dense input');values=model%score_samples(x%dense)
    type is(factor_analysis)
      call require(allocated(x%dense),'FactorAnalysis score_samples requires dense input');values=model%score_samples(x%dense)
    class is(dense_transformer);values=model%bridge_samples_storage(x)
    end select
  end function
  recursive subroutine reset_composition_fit(model,handled)
    ! Constructor-only copies clear private fitted flags and learned branches.
    class(*),intent(inout)::model
    logical,intent(out)::handled
    integer::i
    class(*),allocatable::cloned
    call reset_radius_fit(model,handled);if(handled)return
    call reset_knn_fit(model,handled);if(handled)return
    call reset_imputer_fit(model,handled);if(handled)return
    call reset_dummy_fit(model,handled);if(handled)return
    call reset_theil_fit(model,handled);if(handled)return
    call reset_covariance(model,handled);if(handled)return
    call reset_outlier(model,handled);if(handled)return
    call reset_embedding(model,handled);if(handled)return
    call reset_kernel_feature(model,handled);if(handled)return
    call reset_kmeans_fit(model,handled);if(handled)return
    call reset_transductive_fit(model,handled);if(handled)return
    call reset_manifold_fit(model,handled);if(handled)return
    handled=.true.
    select type(model)
    type is(kernel_density)
      block
        type(kernel_density)::fresh
        fresh%bandwidth=model%bandwidth;fresh%bandwidth_rule=model%bandwidth_rule
        fresh%kernel=model%kernel;fresh%metric=model%metric;fresh%p=model%p
        fresh%metric_params=model%metric_params
        fresh%algorithm=model%algorithm;fresh%leaf_size=model%leaf_size
        fresh%atol=model%atol;fresh%rtol=model%rtol;fresh%breadth_first=model%breadth_first
        if(allocated(model%metric_weights))fresh%metric_weights=model%metric_weights
        model=fresh
      end block
    type is(locally_linear_embedding)
      block
        type(locally_linear_embedding)::fresh
        fresh%n_neighbors=model%n_neighbors
        fresh%neighbors_algorithm=model%neighbors_algorithm
        fresh%n_components=model%n_components
        fresh%reg=model%reg
        fresh%method=model%method
        fresh%hessian_tol=model%hessian_tol
        fresh%modified_tol=model%modified_tol
        fresh%eigen_solver=model%eigen_solver
        fresh%tol=model%tol
        fresh%max_iter=model%max_iter
        fresh%random_state=model%random_state
        model=fresh
      end block
    type is(isomap)
      block
        type(isomap)::fresh
        fresh%n_neighbors=model%n_neighbors
        fresh%neighbors_algorithm=model%neighbors_algorithm
        fresh%n_components=model%n_components
        fresh%metric=model%metric
        fresh%metric_function=>model%metric_function
        fresh%metric_params=model%metric_params
        fresh%p=model%p
        fresh%radius=model%radius
        fresh%path_method=model%path_method
        fresh%eigen_solver=model%eigen_solver
        fresh%tol=model%tol
        fresh%max_iter=model%max_iter
        model=fresh
      end block
    type is(column_transformer)
      block
        type(column_transformer)::fresh
        if(allocated(model%transformers))fresh%transformers=model%transformers
        fresh%remainder=model%remainder;fresh%name_formatter=>model%name_formatter
        fresh%sparse_threshold=model%sparse_threshold
        fresh%verbose_feature_names_out=model%verbose_feature_names_out
        if(allocated(fresh%transformers))then
          do i=1,size(fresh%transformers)
            fresh%transformers(i)%output_start_=1;fresh%transformers(i)%output_stop_=0
            if(allocated(fresh%transformers(i)%model))then
              call clone_model(fresh%transformers(i)%model,cloned)
              call move_alloc(cloned,fresh%transformers(i)%model)
            end if
          end do
        end if
        fresh%remainder%output_start_=1;fresh%remainder%output_stop_=0
        if(allocated(fresh%remainder%model))then
          call clone_model(fresh%remainder%model,cloned)
          call move_alloc(cloned,fresh%remainder%model)
        end if
        model=fresh
      end block
    type is(feature_union)
      block
        type(feature_union)::fresh
        if(allocated(model%transformer_list))fresh%transformer_list=model%transformer_list
        fresh%verbose_feature_names_out=model%verbose_feature_names_out
        if(allocated(fresh%transformer_list))then
          do i=1,size(fresh%transformer_list)
            fresh%transformer_list(i)%output_start_=1;fresh%transformer_list(i)%output_stop_=0
            if(allocated(fresh%transformer_list(i)%model))then
              call clone_model(fresh%transformer_list(i)%model,cloned)
              call move_alloc(cloned,fresh%transformer_list(i)%model)
            end if
          end do
        end if
        model=fresh
      end block
    class is(dense_transformer)
      call model%bridge_reset()
    class default
      handled=.false.
    end select
  end subroutine
  subroutine mixed_scale(block,weight)
    type(composition_matrix),intent(inout)::block
    real(dp),intent(in)::weight
    integer::k
    call composition_validate(block)
    if(allocated(block%sparse))then
      do k=1,size(block%sparse%data)
        block%sparse%data(k)=ieee_product(block%sparse%data(k),weight)
      end do
    else
      call scale_block(block%dense,weight)
    end if
  end subroutine
  function csc_roundtrip(x)result(y)
    ! CSC -> CSR traverses columns in ascending order and retains duplicate ties.
    ! Stable row merges avoid a workspace proportional to the feature count.
    type(csr_matrix),intent(in)::x
    type(csr_matrix)::y
    integer,allocatable::order(:),temp(:)
    integer::row,first,last,n,width,a,b,ae,be,k,start,i
    y=x;n=maxval(x%indptr(2:)-x%indptr(:x%n_rows))
    n=max(0,n);allocate(order(n),temp(n))
    do row=1,x%n_rows
      first=x%indptr(row);last=x%indptr(row+1)-1;n=last-first+1
      order(:n)=[(i,i=first,last)];width=1
      do while(width<n)
        start=1
        do while(start<=n)
          a=start;ae=int(min(int(start,int64)+width,int(n,int64)+1));b=ae
          be=int(min(int(start,int64)+2_int64*width,int(n,int64)+1));k=start
          do while(a<ae.and.b<be)
            if(x%indices(order(a))<=x%indices(order(b)))then
              temp(k)=order(a);a=a+1
            else
              temp(k)=order(b);b=b+1
            end if
            k=k+1
          end do
          do while(a<ae)
            temp(k)=order(a);k=k+1;a=a+1
          end do
          do while(b<be)
            temp(k)=order(b);k=k+1;b=b+1
          end do
          start=be
        end do
        order(:n)=temp(:n)
        if(width>n/2)exit
        width=width*2
      end do
      y%indices(first:last)=x%indices(order(:n));y%data(first:last)=x%data(order(:n))
    end do
  end function
  function mixed_stack(blocks,n)result(z)
    ! sklearn FeatureUnion._hstack / SciPy _construct._block (BSD).
    ! All-CSR fast path retains raw storage; mixed COO path canonicalizes.
    type(composition_matrix),intent(in)::blocks(:)
    integer,intent(in)::n
    type(composition_matrix)::z
    type(composition_matrix),allocatable::packed(:)
    type(csr_matrix)::sorted
    integer(int64)::columns,stored
    integer::i,j,k,a,b,width,rows,offset,used,start,finish,col
    logical::any_sparse,any_dense,all_csr,all_csc
    any_sparse=.false.;any_dense=.false.;all_csr=.true.;all_csc=.true.;columns=0;rows=-1
    do i=1,size(blocks)
      if(.not.allocated(blocks(i)%dense).and..not.allocated(blocks(i)%sparse))cycle
      call composition_validate(blocks(i))
      if(rows<0)rows=blocks(i)%n_rows()
      call require(rows==blocks(i)%n_rows(),'composition branch sample counts differ')
      columns=columns+blocks(i)%n_cols()
      any_sparse=any_sparse.or.allocated(blocks(i)%sparse)
      any_dense=any_dense.or.allocated(blocks(i)%dense)
      all_csr=all_csr.and.allocated(blocks(i)%sparse).and.blocks(i)%source_format()==1
      all_csc=all_csc.and.allocated(blocks(i)%sparse).and.blocks(i)%source_format()==2
    end do
    call require(columns<int(huge(1),int64),'composition output width exceeds integer range')
    if(rows<0)rows=n
    if(.not.any_sparse)then
      allocate(z%dense(rows,int(columns)));offset=0
      do i=1,size(blocks)
        if(.not.allocated(blocks(i)%dense))cycle
        width=size(blocks(i)%dense,2);z%dense(:,offset+1:offset+width)=blocks(i)%dense;offset=offset+width
      end do
      return
    end if
    allocate(packed(size(blocks)));stored=0
    do i=1,size(blocks)
      if(allocated(blocks(i)%sparse))then
        packed(i)%sparse=blocks(i)%sparse
        if(blocks(i)%source_format()==2)packed(i)%sparse=csc_roundtrip(packed(i)%sparse)
      else if(allocated(blocks(i)%dense))then
        packed(i)%sparse=csr_from_dense(blocks(i)%dense)
      else
        cycle
      end if
      stored=stored+packed(i)%sparse%nnz()
    end do
    call require(stored<int(huge(1),int64),'composition stored count exceeds integer range')
    allocate(z%sparse);z%sparse%n_rows=rows;z%sparse%n_cols=int(columns)
    allocate(z%sparse%indptr(rows+1),z%sparse%indices(int(stored)),z%sparse%data(int(stored)))
    used=0;z%sparse%indptr(1)=1
    do j=1,rows
      offset=0
      do i=1,size(packed)
        if(.not.allocated(packed(i)%sparse))cycle
        associate(block=>packed(i)%sparse)
          a=block%indptr(j);b=block%indptr(j+1)-1;width=b-a+1
          z%sparse%indices(used+1:used+width)=block%indices(a:b)+offset
          z%sparse%data(used+1:used+width)=block%data(a:b)
          used=used+width;offset=offset+block%n_cols
        end associate
      end do
      z%sparse%indptr(j+1)=used+1
    end do
    if(.not.all_csr.and..not.all_csc)then
      sorted=svm_sorted(z%sparse);used=0
      do j=1,rows
        start=sorted%indptr(j);finish=sorted%indptr(j+1)-1;k=start
        do while(k<=finish)
          col=sorted%indices(k);used=used+1
          z%sparse%indices(used)=col;z%sparse%data(used)=sorted%data(k);k=k+1
          do while(k<=finish)
            if(sorted%indices(k)/=col)exit
            z%sparse%data(used)=ieee_difference(z%sparse%data(used),-sorted%data(k));k=k+1
          end do
        end do
        z%sparse%indptr(j+1)=used+1
      end do
      z%sparse%indices=z%sparse%indices(:used);z%sparse%data=z%sparse%data(:used)
    end if
    call z%sparse%validate()
  end function
  recursive subroutine sparse_fit_model(model,x,names)
    class(*),intent(inout)::model
    type(csr_matrix),intent(in)::x
    type(feature_string),optional,intent(in)::names(:)
    type(composition_matrix)::input
    call require(.not.iterative_supported(model),'IterativeImputer requires dense input')
    if(embedding_supported(model))then
      input%sparse=x;input=embedding_fit_map(model,input,names,.false.);return
    end if
    if(kernel_feature_supported(model))then
      input%sparse=x;call kernel_feature_fit(model,input,names);return
    end if
    if(kmeans_supported(model))then
      input%sparse=x;call fit_kmeans_storage(model,input);return
    end if
    select type(model)
    type is(function_transformer)
      call model%fit(x,names)
    type is(feature_union)
      call model%fit(x,names)
    type is(column_transformer)
      call model%fit(x,names)
    type is(standard_scaler)
      call model%fit(x)
    type is(maxabs_scaler)
      call model%fit(x)
    type is(robust_scaler)
      call model%fit(x)
    type is(quantile_transformer)
      call model%fit(x)
    type is(simple_imputer)
      call model%fit(x,names)
    type is(pca)
      call model%fit(x)
    type is(truncated_svd)
      call model%fit(x)
    type is(isomap)
      call model%fit(x)
    type is(kernel_pca)
      call model%fit(x)
    type is(incremental_pca)
      call model%fit(x)
    type is(nmf)
      call model%fit(x)
    type is(mini_batch_nmf)
      call model%fit(x)
    type is(latent_dirichlet_allocation)
      call model%fit(x)
    type is(variance_threshold)
      call model%fit(x)
    type is(missing_indicator)
      call model%fit(x)
    class is(dense_transformer)
      input%sparse=x;call model%fit_storage(input,names)
    class default
      call require(.false.,'FeatureUnion transformer does not support CSR input')
    end select
  end subroutine
  recursive function sparse_transform_model(model,x)result(z)
    class(*),intent(in)::model
    type(csr_matrix),intent(in)::x
    type(composition_matrix)::z,input
    call require(.not.iterative_supported(model),'IterativeImputer requires dense input')
    if(embedding_supported(model))then
      input%sparse=x;z=embedding_map(model,input);return
    end if
    if(kernel_feature_supported(model))then
      input%sparse=x;z=kernel_feature_map(model,input);return
    end if
    if(kmeans_supported(model))then
      input%sparse=x;z%dense=map_kmeans_storage(model,input);return
    end if
    select type(model)
    type is(function_transformer)
      if(associated(model%func_csr_to_dense))then
        z%dense=model%transform_to_dense(x)
      else
        z%sparse=model%transform(x)
      end if
    type is(feature_union)
      z=model%transform_mixed(x)
    type is(column_transformer)
      z=model%transform_mixed(x)
    type is(standard_scaler)
      z%sparse=model%transform(x)
    type is(maxabs_scaler)
      z%sparse=model%transform(x)
    type is(robust_scaler)
      z%sparse=model%transform(x)
    type is(quantile_transformer)
      z%sparse=model%transform(x);call z%set_source_format(2)
    type is(simple_imputer)
      z%sparse=model%transform(x);call z%set_source_format(2)
    type is(pca)
      z%dense=model%transform(x)
    type is(truncated_svd)
      z%dense=model%transform(x)
    type is(isomap)
      z%dense=model%transform(x)
    type is(kernel_pca)
      z%dense=model%transform(x)
    type is(incremental_pca)
      z%dense=model%transform(x)
    type is(nmf)
      z%dense=model%transform(x)
    type is(mini_batch_nmf)
      z%dense=model%transform(x)
    type is(latent_dirichlet_allocation)
      z%dense=model%transform(x)
    type is(variance_threshold)
      z%sparse=model%transform(x)
    type is(missing_indicator)
      z%sparse=model%transform(x);call z%set_source_format(2)
    class is(dense_transformer)
      input%sparse=x;z=model%map_storage(input)
    class default
      call require(.false.,'FeatureUnion transformer does not support CSR input')
    end select
  end function
  recursive function mixed_transform_model(model,x)result(z)
    class(*),intent(in)::model
    real(dp),intent(in)::x(:,:)
    type(composition_matrix)::z,input
    if(embedding_supported(model))then
      input%dense=x;z=embedding_map(model,input);return
    end if
    select type(model)
    type is(function_transformer)
      if(associated(model%func_dense_to_csr))then
        z%sparse=model%transform_to_csr(x)
      else
        z%dense=model%transform(x)
      end if
    type is(feature_union)
      z=model%transform_mixed(x)
    type is(column_transformer)
      z=model%transform_mixed(x)
    class is(dense_transformer)
      input%dense=x;z=model%map_storage(input)
    class default
      z%dense=transform_model(model,x)
    end select
  end function
  recursive function mixed_fit_model(model,x,names)result(z)
    class(*),intent(inout)::model
    real(dp),intent(in)::x(:,:)
    type(feature_string),optional,intent(in)::names(:)
    type(composition_matrix)::z,input
    if(iterative_supported(model))then
      input%dense=x;z=fit_iterative_map(model,input,names,.true.);return
    end if
    if(embedding_supported(model))then
      input%dense=x;z=embedding_fit_map(model,input,names,.true.);return
    end if
    select type(model)
    type is(feature_union)
      z=model%fit_transform_mixed(x,names)
    type is(column_transformer)
      z=model%fit_transform_mixed(x,names)
    type is(function_transformer)
      call model%fit(x,names);z=mixed_transform_model(model,x)
    class is(dense_transformer)
      input%dense=x;z=model%fit_map_storage(input,names)
    class default
      z%dense=fit_transform_model(model,x,names)
    end select
  end function
  recursive function sparse_fit_map(model,x,names)result(z)
    class(*),intent(inout)::model
    type(csr_matrix),intent(in)::x
    type(feature_string),optional,intent(in)::names(:)
    type(composition_matrix)::z,input
    call require(.not.iterative_supported(model),'IterativeImputer requires dense input')
    if(embedding_supported(model))then
      input%sparse=x;z=embedding_fit_map(model,input,names,.true.);return
    end if
    if(kernel_feature_supported(model))then
      input%sparse=x;z=kernel_feature_fit_map(model,input,names);return
    end if
    if(kmeans_supported(model))then
      input%sparse=x;z%dense=fit_map_kmeans_storage(model,input);return
    end if
    select type(model)
    type is(feature_union)
      z=model%fit_transform_mixed(x,names)
    type is(column_transformer)
      z=model%fit_transform_mixed(x,names)
    type is(pca)
      z%dense=model%fit_transform(x)
    type is(truncated_svd)
      z%dense=model%fit_transform(x)
    type is(isomap)
      z%dense=model%fit_transform(x)
    type is(kernel_pca)
      z%dense=model%fit_transform(x)
    type is(incremental_pca)
      z%dense=model%fit_transform(x)
    type is(nmf)
      z%dense=model%fit_transform(x)
    type is(mini_batch_nmf)
      z%dense=model%fit_transform(x)
    type is(latent_dirichlet_allocation)
      z%dense=model%fit_transform(x)
    class is(dense_transformer)
      input%sparse=x;z=model%fit_map_storage(input,names)
    class default
      call sparse_fit_model(model,x,names);z=sparse_transform_model(model,x)
    end select
  end function
  subroutine union_prepare(self,p,names)
    class(feature_union),intent(inout)::self
    integer,intent(in)::p
    type(feature_string),optional,intent(in)::names(:)
    type(function_transformer)::identity
    integer::i
    self%fitted_=.false.
    if(.not.allocated(self%transformer_list))allocate(self%transformer_list(0))
    call validate_branches(self%transformer_list,.false.)
    call record_names(self%feature_names_in_,p,names);self%n_features_in_=p
    identity%feature_names_out='one-to-one'
    do i=1,size(self%transformer_list)
      associate(branch=>self%transformer_list(i))
        branch%output_start_=1;branch%output_stop_=0
        if(branch%action/='passthrough')cycle
        if(allocated(branch%model))deallocate(branch%model)
        allocate(branch%model,source=identity);branch%action='transform'
      end associate
    end do
  end subroutine
  recursive subroutine union_fit_csr(self,x,feature_names)
    class(feature_union),intent(inout)::self
    type(csr_matrix),intent(in)::x
    type(feature_string),optional,intent(in)::feature_names(:)
    integer::i
    call x%validate();call union_prepare(self,x%n_cols,feature_names)
    do i=1,size(self%transformer_list)
      associate(branch=>self%transformer_list(i))
        if(branch%action=='drop')cycle
        call sparse_fit_model(branch%model,x,feature_names)
      end associate
    end do
    self%n_features_out_=-1;self%fitted_=.true.
  end subroutine
  recursive function union_mixed_fit_dense(self,x,feature_names)result(z)
    class(feature_union),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    type(feature_string),optional,intent(in)::feature_names(:)
    type(composition_matrix)::z
    type(composition_matrix),allocatable::blocks(:)
    integer::i,width
    integer(int64)::start
    call union_prepare(self,size(x,2),feature_names)
    allocate(blocks(size(self%transformer_list)));start=1
    do i=1,size(blocks)
      associate(branch=>self%transformer_list(i))
        if(branch%action=='drop')cycle
        blocks(i)=mixed_fit_model(branch%model,x,feature_names)
        call mixed_scale(blocks(i),branch%weight)
        width=blocks(i)%n_cols()
        call require(start+int(width,int64)<=int(huge(1),int64),'composition output width exceeds integer range')
        branch%output_start_=int(start);branch%output_stop_=int(start+width-1);start=start+width
      end associate
    end do
    z=mixed_stack(blocks,size(x,1));self%n_features_out_=z%n_cols();self%fitted_=.true.
  end function
  recursive function union_mixed_fit_csr(self,x,feature_names)result(z)
    class(feature_union),intent(inout)::self
    type(csr_matrix),intent(in)::x
    type(feature_string),optional,intent(in)::feature_names(:)
    type(composition_matrix)::z
    type(composition_matrix),allocatable::blocks(:)
    integer::i,width
    integer(int64)::start
    call x%validate();call union_prepare(self,x%n_cols,feature_names)
    allocate(blocks(size(self%transformer_list)));start=1
    do i=1,size(blocks)
      associate(branch=>self%transformer_list(i))
        if(branch%action=='drop')cycle
        blocks(i)=sparse_fit_map(branch%model,x,feature_names)
        call mixed_scale(blocks(i),branch%weight)
        width=blocks(i)%n_cols()
        call require(start+int(width,int64)<=int(huge(1),int64),'composition output width exceeds integer range')
        branch%output_start_=int(start);branch%output_stop_=int(start+width-1);start=start+width
      end associate
    end do
    z=mixed_stack(blocks,x%n_rows);self%n_features_out_=z%n_cols();self%fitted_=.true.
  end function
  recursive function union_mixed_dense(self,x)result(z)
    class(feature_union),intent(in)::self
    real(dp),intent(in)::x(:,:)
    type(composition_matrix)::z
    type(composition_matrix),allocatable::blocks(:)
    integer::i
    call require(self%fitted_,'FeatureUnion is not fitted')
    allocate(blocks(size(self%transformer_list)))
    do i=1,size(blocks)
      associate(branch=>self%transformer_list(i))
        if(branch%action=='drop')cycle
        blocks(i)=mixed_transform_model(branch%model,x);call mixed_scale(blocks(i),branch%weight)
      end associate
    end do
    z=mixed_stack(blocks,size(x,1))
  end function
  recursive function union_mixed_csr(self,x)result(z)
    class(feature_union),intent(in)::self
    type(csr_matrix),intent(in)::x
    type(composition_matrix)::z
    type(composition_matrix),allocatable::blocks(:)
    integer::i
    call require(self%fitted_,'FeatureUnion is not fitted');call x%validate()
    allocate(blocks(size(self%transformer_list)))
    do i=1,size(blocks)
      associate(branch=>self%transformer_list(i))
        if(branch%action=='drop')cycle
        blocks(i)=sparse_transform_model(branch%model,x);call mixed_scale(blocks(i),branch%weight)
      end associate
    end do
    z=mixed_stack(blocks,x%n_rows)
  end function
  function integer_text(i) result(s)
    integer, intent(in) :: i
    character(:), allocatable :: s
    character(32) :: buffer
    write(buffer,'(i0)') i;s=trim(buffer)
  end function
  function real_text(x) result(s)
    ! Shortest round-trip decimal, with Python float exponent/decimal layout.
    real(dp), intent(in) :: x
    character(:), allocatable :: s,digits,mantissa,signpart,exponent_text
    character(64) :: buffer,fmt
    real(dp) :: back
    integer :: d,e,pos,point,ios
    if(ieee_is_nan(x)) then
      s='nan';return
    end if
    if(.not.ieee_is_finite(x)) then
      s='inf';if(x<0) s='-inf'
      return
    end if
    signpart='';if(ieee_is_negative(x)) signpart='-'
    if(x==0) then
      s=signpart//'0.0';return
    end if
    do d=1,17
      write(fmt,'(a,i0,a)') '(es26.',d-1,'e3)'
      write(buffer,fmt) abs(x)
      pos=index(buffer,'E');if(pos==0) pos=index(buffer,'e')
      read(buffer(pos+1:),*) e
      if(e>308) cycle
      if(e==308) then
        if(adjustl(buffer(:pos-1))>'1.7976931348623157') cycle
      end if
      read(buffer,*,iostat=ios) back
      if(ios==0) then
        if(back==abs(x)) exit
      end if
    end do
    buffer=adjustl(buffer);pos=index(buffer,'E');if(pos==0) pos=index(buffer,'e')
    read(buffer(pos+1:),*) e
    mantissa=trim(buffer(:pos-1));point=index(mantissa,'.')
    digits=mantissa(:point-1)//mantissa(point+1:)
    do while(len(digits)>1)
      if(digits(len(digits):)/='0') exit
      digits=digits(:len(digits)-1)
    end do
    if(e>=-4.and.e<16) then
      point=e+1
      if(point<=0) then
        s='0.'//repeat('0',-point)//digits
      else if(point>=len(digits)) then
        s=digits//repeat('0',point-len(digits))//'.0'
      else
        s=digits(:point)//'.'//digits(point+1:)
      end if
    else
      exponent_text=integer_text(abs(e))
      if(len(exponent_text)<2) exponent_text='0'//exponent_text
      s=digits(:1)
      if(len(digits)>1) s=s//'.'//digits(2:)
      if(e<0) then
        s=s//'e-'//exponent_text
      else
        s=s//'e+'//exponent_text
      end if
    end if
    s=signpart//s
  end function
  logical function same_name(a,b) result(same)
    character(*), intent(in) :: a,b
    same=len(a)==len(b)
    if(same) same=a==b
  end function
  function input_names(p,supplied,stored) result(names)
    integer, intent(in) :: p
    type(feature_string), optional, intent(in) :: supplied(:),stored(:)
    type(feature_string), allocatable :: names(:)
    integer :: i
    if(present(supplied)) then
      call require(size(supplied)==p,'composition feature name count mismatch')
      do i=1,p
        call require(allocated(supplied(i)%text),'composition feature name is unallocated')
      end do
      names=supplied
      if(present(stored)) then
        call require(size(stored)==p,'composition stored feature name count mismatch')
        do i=1,p
          call require(same_name(names(i)%text,stored(i)%text),'composition input feature names differ')
        end do
      end if
    else if(present(stored)) then
      names=stored
    else
      allocate(names(p))
      do i=1,p
        names(i)%text='x'//integer_text(i-1)
      end do
    end if
  end function
  subroutine record_names(stored,p,supplied)
    type(feature_string), allocatable, intent(inout) :: stored(:)
    integer, intent(in) :: p
    type(feature_string), optional, intent(in) :: supplied(:)
    type(feature_string), allocatable :: checked(:)
    if(allocated(stored)) deallocate(stored)
    if(present(supplied)) then
      checked=input_names(p,supplied);stored=checked
    end if
  end subroutine
  logical function reserved_name(name,is_column) result(reserved)
    character(*), intent(in) :: name
    logical, intent(in) :: is_column
    character(25), parameter :: controls(9)=[character(25) :: 'n_jobs','transformer_weights','verbose', &
      'verbose_feature_names_out','transformers','remainder','sparse_threshold','force_int_remainder_cols','transformer_list']
    integer :: i,last
    reserved=.false.;last=4
    if(is_column) last=8
    do i=1,last
      if(same_name(name,trim(controls(i)))) reserved=.true.
    end do
    if(.not.is_column) reserved=reserved.or.same_name(name,'transformer_list')
  end function
  subroutine validate_branches(branches,is_column)
    type(transformer_branch), intent(in) :: branches(:)
    logical, intent(in) :: is_column
    integer :: i,j
    do i=1,size(branches)
      call require(allocated(branches(i)%name),'composition branch name is unallocated')
      call require(index(branches(i)%name,'__')==0,'composition branch name contains __')
      call require(.not.reserved_name(branches(i)%name,is_column),'composition name conflicts with a control')
      do j=1,i-1
        call require(.not.same_name(branches(i)%name,branches(j)%name),'composition branch names must be unique')
      end do
      call validate_branch(branches(i))
    end do
  end subroutine
  subroutine validate_branch(branch)
    type(transformer_branch), intent(in) :: branch
    call require(any(branch%action==['transform       ','drop            ','passthrough     ']), &
      'composition invalid branch action')
    if(branch%action=='transform') then
      call require(allocated(branch%model),'composition branch transformer is unallocated')
      call require(supported(branch%model),'composition unsupported transformer')
    end if
  end subroutine
  recursive logical function supported(model) result(ok)
    class(*), intent(in) :: model
    ok=.true.
    if(iterative_supported(model))then
      ok=.true.;return
    end if
    if(embedding_supported(model))then
      ok=.true.;return
    end if
    if(kernel_feature_supported(model))then
      ok=.true.;return
    end if
    if(kmeans_supported(model))then
      ok=.true.;return
    end if
    select type(model)
    type is(function_transformer)
    type is(column_transformer)
    type is(feature_union)
    type is(standard_scaler)
    type is(minmax_scaler)
    type is(maxabs_scaler)
    type is(robust_scaler)
    type is(simple_imputer)
    type is(one_hot_encoder)
    type is(ordinal_encoder)
    type is(knn_imputer)
    type is(missing_indicator)
    type is(power_transformer)
    type is(quantile_transformer)
    type is(kbins_discretizer)
    type is(spline_transformer)
    type is(feature_agglomeration)
    type is(pca)
    type is(truncated_svd)
    type is(fast_ica)
    type is(factor_analysis)
    type is(locally_linear_embedding)
    type is(isomap)
    type is(kernel_pca)
    type is(incremental_pca)
    type is(nmf)
    type is(mini_batch_nmf)
    type is(latent_dirichlet_allocation)
    type is(sparse_pca)
    type is(mini_batch_sparse_pca)
    type is(dictionary_learning)
    type is(mini_batch_dictionary_learning)
    type is(sparse_coder)
    type is(variance_threshold)
    class is(dense_transformer)
      ok=model%can_transform()
    class default
      ok=.false.
    end select
  end function
  recursive subroutine clone_model(prototype,model)
    class(*), intent(in) :: prototype
    class(*), allocatable, intent(out) :: model
    type(function_transformer) :: fresh
    logical::handled
    select type(prototype)
    type is(function_transformer)
      fresh=prototype
      fresh%n_features_in_=0;fresh%inverse_checked_=.false.;fresh%inverse_consistent_=.true.
      if(allocated(fresh%feature_names_in_))deallocate(fresh%feature_names_in_)
      allocate(model,source=fresh)
    type is(locally_linear_embedding)
      allocate(model,source=prototype)
      call reset_composition_fit(model,handled)
    type is(isomap)
      allocate(model,source=prototype)
      call reset_composition_fit(model,handled)
    class default
      if(imputer_estimator_supported(prototype))then
        call clone_imputer_estimator(prototype,model)
      else
        allocate(model,source=prototype)
        call reset_composition_fit(model,handled)
        if(.not.handled)then
          call reset_sgd_fit(model);call reset_mlp_fit(model)
        end if
      end if
    end select
  end subroutine
  recursive subroutine fit_model(model,x,names)
    class(*), intent(inout) :: model
    real(dp), intent(in) :: x(:,:)
    type(feature_string), optional, intent(in) :: names(:)
    type(composition_matrix)::input
    if(iterative_supported(model))then
      input%dense=x
      block
        type(composition_matrix)::discard
        discard=fit_iterative_map(model,input,names,.false.)
      end block
      return
    end if
    if(embedding_supported(model))then
      input%dense=x;input=embedding_fit_map(model,input,names,.false.);return
    end if
    if(kernel_feature_supported(model))then
      input%dense=x;call kernel_feature_fit(model,input,names);return
    end if
    if(kmeans_supported(model))then
      input%dense=x;call fit_kmeans_storage(model,input);return
    end if
    select type(model)
    type is(function_transformer)
      call model%fit(x,names)
    type is(column_transformer)
      call model%fit(x,names)
    type is(feature_union)
      call model%fit(x,names)
    type is(standard_scaler)
      call model%fit(x)
    type is(minmax_scaler)
      call model%fit(x)
    type is(maxabs_scaler)
      call model%fit(x)
    type is(robust_scaler)
      call model%fit(x)
    type is(simple_imputer)
      call model%fit(x,names)
    type is(one_hot_encoder)
      call model%fit(x,names)
    type is(ordinal_encoder)
      call model%fit(x)
    type is(knn_imputer)
      call model%fit(x,names)
    type is(missing_indicator)
      call model%fit(x)
    type is(power_transformer)
      call model%fit(x)
    type is(quantile_transformer)
      call model%fit(x)
    type is(kbins_discretizer)
      call model%fit(x,feature_names=names)
    type is(spline_transformer)
      call model%fit(x,feature_names=names)
    type is(feature_agglomeration)
      call model%fit(x)
    type is(pca)
      call model%fit(x)
    type is(truncated_svd)
      call model%fit(x)
    type is(fast_ica)
      call model%fit(x)
    type is(factor_analysis)
      call model%fit(x)
    type is(locally_linear_embedding)
      call model%fit(x)
    type is(isomap)
      call model%fit(x)
    type is(kernel_pca)
      call model%fit(x)
    type is(incremental_pca)
      call model%fit(x)
    type is(nmf)
      call model%fit(x)
    type is(mini_batch_nmf)
      call model%fit(x)
    type is(latent_dirichlet_allocation)
      call model%fit(x)
    type is(sparse_pca)
      call model%fit(x)
    type is(mini_batch_sparse_pca)
      call model%fit(x)
    type is(dictionary_learning)
      call model%fit(x)
    type is(mini_batch_dictionary_learning)
      call model%fit(x)
    type is(sparse_coder)
      call model%fit(x)
    type is(variance_threshold)
      call model%fit(x)
    class is(dense_transformer)
      call model%fit_data(x,names)
    class default
      call require(.false.,'composition unsupported transformer')
    end select
  end subroutine
  recursive function fit_transform_model(model,x,names) result(z)
    class(*), intent(inout) :: model
    real(dp), intent(in) :: x(:,:)
    type(feature_string), optional, intent(in) :: names(:)
    real(dp), allocatable :: z(:,:)
    type(composition_matrix)::input,output
    if(iterative_supported(model))then
      input%dense=x;output=fit_iterative_map(model,input,names,.true.);z=output%dense;return
    end if
    if(embedding_supported(model))then
      input%dense=x;output=embedding_fit_map(model,input,names,.true.);z=output%to_dense();return
    end if
    if(kernel_feature_supported(model))then
      input%dense=x;output=kernel_feature_fit_map(model,input,names);z=output%dense;return
    end if
    if(kmeans_supported(model))then
      input%dense=x;z=fit_map_kmeans_storage(model,input);return
    end if
    select type(model)
    type is(fast_ica)
      z=model%fit_transform(x)
    type is(factor_analysis)
      z=model%fit_transform(x)
    type is(locally_linear_embedding)
      z=model%fit_transform(x)
    type is(isomap)
      z=model%fit_transform(x)
    type is(kernel_pca)
      z=model%fit_transform(x)
    type is(incremental_pca)
      z=model%fit_transform(x)
    type is(nmf)
      z=model%fit_transform(x)
    type is(mini_batch_nmf)
      z=model%fit_transform(x)
    type is(latent_dirichlet_allocation)
      z=model%fit_transform(x)
    type is(sparse_pca)
      z=model%fit_transform(x)
    type is(mini_batch_sparse_pca)
      z=model%fit_transform(x)
    type is(dictionary_learning)
      z=model%fit_transform(x)
    type is(mini_batch_dictionary_learning)
      z=model%fit_transform(x)
    type is(sparse_coder)
      z=model%fit_transform(x)
    type is(column_transformer)
      z=model%fit_transform(x,names)
    type is(feature_union)
      z=model%fit_transform(x,names)
    class is(dense_transformer)
      z=model%fit_map_data(x,names)
    class default
      call fit_model(model,x,names);z=transform_model(model,x)
    end select
  end function
  recursive function transform_model(model,x) result(z)
    class(*), intent(in) :: model
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: z(:,:)
    type(composition_matrix)::input,output
    if(iterative_supported(model))then
      z=map_iterative_readonly(model,x);return
    end if
    if(embedding_supported(model))then
      input%dense=x;output=embedding_map(model,input);z=output%to_dense();return
    end if
    if(kernel_feature_supported(model))then
      input%dense=x;output=kernel_feature_map(model,input);z=output%dense;return
    end if
    if(kmeans_supported(model))then
      input%dense=x;z=map_kmeans_storage(model,input);return
    end if
    select type(model)
    type is(function_transformer)
      z=model%transform(x)
    type is(column_transformer)
      z=model%transform(x)
    type is(feature_union)
      z=model%transform(x)
    type is(standard_scaler)
      z=model%transform(x)
    type is(minmax_scaler)
      z=model%transform(x)
    type is(maxabs_scaler)
      z=model%transform(x)
    type is(robust_scaler)
      z=model%transform(x)
    type is(simple_imputer)
      z=model%transform(x)
    type is(one_hot_encoder)
      z=model%transform(x)
    type is(ordinal_encoder)
      z=model%transform(x)
    type is(knn_imputer)
      z=model%transform(x)
    type is(power_transformer)
      z=model%transform(x)
    type is(quantile_transformer)
      z=model%transform(x)
    type is(kbins_discretizer)
      z=model%transform(x)
    type is(spline_transformer)
      z=model%transform(x)
    type is(feature_agglomeration)
      z=model%transform(x)
    type is(pca)
      z=model%transform(x)
    type is(truncated_svd)
      z=model%transform(x)
    type is(fast_ica)
      z=model%transform(x)
    type is(factor_analysis)
      z=model%transform(x)
    type is(locally_linear_embedding)
      z=model%transform(x)
    type is(isomap)
      z=model%transform(x)
    type is(kernel_pca)
      z=model%transform(x)
    type is(incremental_pca)
      z=model%transform(x)
    type is(nmf)
      z=model%transform(x)
    type is(mini_batch_nmf)
      z=model%transform(x)
    type is(latent_dirichlet_allocation)
      z=model%transform(x)
    type is(sparse_pca)
      z=model%transform(x)
    type is(mini_batch_sparse_pca)
      z=model%transform(x)
    type is(dictionary_learning)
      z=model%transform(x)
    type is(mini_batch_dictionary_learning)
      z=model%transform(x)
    type is(sparse_coder)
      z=model%transform(x)
    type is(variance_threshold)
      z=model%transform(x)
    type is(missing_indicator)
      z=merge(1._dp,0._dp,model%transform(x))
    class is(dense_transformer)
      z=model%map_data(x)
    class default
      call require(.false.,'composition unsupported transformer')
    end select
  end function
  function wrap_names(text)result(names)
    character(*),intent(in)::text(:)
    type(feature_string),allocatable::names(:)
    integer::i
    allocate(names(size(text)))
    do i=1,size(text)
      names(i)%text=text(i)
    end do
  end function
  recursive function model_names(model,input) result(names)
    class(*), intent(in) :: model
    type(feature_string), intent(in) :: input(:)
    type(feature_string), allocatable :: names(:)
    integer :: i,j,k,n
    character(:), allocatable :: prefix
    if(iterative_supported(model))then
      names=iterative_feature_names(model,input);return
    end if
    if(embedding_supported(model))then
      names=embedding_names(model,input);return
    end if
    if(kernel_feature_supported(model))then
      names=kernel_feature_names(model,input);return
    end if
    if(kmeans_supported(model))then
      names=kmeans_names(model,input);return
    end if
    select type(model)
    type is(feature_agglomeration)
      call require(size(input)==model%n_features_in_,'input_features length mismatch')
      names=model%get_feature_names_out()
    type is(fast_ica)
      names=wrap_names(model%get_feature_names_out())
      call require(size(input)==size(model%components_,2),'input_features length mismatch')
    type is(factor_analysis)
      names=wrap_names(model%get_feature_names_out())
      call require(size(input)==size(model%components_,2),'input_features length mismatch')
    type is(locally_linear_embedding)
      names=model%get_feature_names_out()
      call require(size(input)==model%n_features_in_,'input_features length mismatch')
    type is(isomap)
      names=model%get_feature_names_out()
      call require(size(input)==model%n_features_in_,'input_features length mismatch')
    type is(kernel_pca)
      names=wrap_names(model%get_feature_names_out())
      call require(size(input)==model%n_features_in_,'input_features length mismatch')
    type is(incremental_pca)
      names=wrap_names(model%get_feature_names_out())
      call require(size(input)==model%n_features_in_,'input_features length mismatch')
    type is(nmf)
      names=wrap_names(model%get_feature_names_out())
      call require(size(input)==model%n_features_in_,'input_features length mismatch')
    type is(mini_batch_nmf)
      names=wrap_names(model%get_feature_names_out())
      call require(size(input)==model%n_features_in_,'input_features length mismatch')
    type is(latent_dirichlet_allocation)
      names=wrap_names(model%get_feature_names_out())
      call require(size(input)==model%n_features_in_,'input_features length mismatch')
    type is(sparse_pca)
      names=wrap_names(model%get_feature_names_out())
      call require(size(input)==model%n_features_in_,'input_features length mismatch')
    type is(mini_batch_sparse_pca)
      names=wrap_names(model%get_feature_names_out())
      call require(size(input)==model%n_features_in_,'input_features length mismatch')
    type is(dictionary_learning)
      names=wrap_names(model%get_feature_names_out())
      call require(size(input)==model%n_features_in_,'input_features length mismatch')
    type is(mini_batch_dictionary_learning)
      names=wrap_names(model%get_feature_names_out())
      call require(size(input)==model%n_features_in_,'input_features length mismatch')
    type is(sparse_coder)
      names=wrap_names(model%get_feature_names_out())
      call require(size(input)==size(model%dictionary,2),'input_features length mismatch')
    type is(function_transformer)
      names=model%get_feature_names_out(input)
    type is(column_transformer)
      names=model%get_feature_names_out(input)
    type is(feature_union)
      names=model%get_feature_names_out(input)
    type is(simple_imputer)
      names=model%get_feature_names_out(input)
    type is(pca)
      call require(size(input)==model%n_features_in_,'input_features length mismatch')
      allocate(names(size(model%components_,1)))
      do i=1,size(names)
        names(i)%text='pca'//integer_text(i-1)
      end do
    type is(truncated_svd)
      call require(size(input)==model%n_features_in_,'input_features length mismatch')
      allocate(names(size(model%components_,1)))
      do i=1,size(names)
        names(i)%text='truncatedsvd'//integer_text(i-1)
      end do
    type is(one_hot_encoder)
      names=model%get_feature_names_out(input)
    type is(kbins_discretizer)
      names=model%get_feature_names_out(input)
    type is(spline_transformer)
      names=model%get_feature_names_out(input)
    type is(variance_threshold)
      names=pack(input,model%support_)
    type is(missing_indicator)
      allocate(names(size(model%features_)))
      do i=1,size(names)
        names(i)%text='missingindicator_'//input(model%features_(i))%text
      end do
    type is(knn_imputer)
      names=model%get_feature_names_out(input)
    class is(dense_transformer)
      names=model%feature_names(input)
    class default
      call require(supported(model),'composition unsupported transformer')
      names=input
    end select
  end function
  integer function find_name(names,name) result(index_found)
    type(feature_string), intent(in) :: names(:)
    character(*), intent(in) :: name
    integer :: i
    index_found=0
    do i=1,size(names)
      call require(allocated(names(i)%text),'composition feature name is unallocated')
      if(.not.same_name(names(i)%text,name)) cycle
      call require(index_found==0,'composition selected feature name is not unique')
      index_found=i
    end do
    call require(index_found>0,'composition selected feature name is missing')
  end function
  function selected_columns(branch,x,names,has_names) result(columns)
    type(transformer_branch), intent(in) :: branch
    real(dp), intent(in) :: x(:,:)
    type(feature_string), intent(in) :: names(:)
    logical, intent(in) :: has_names
    integer, allocatable :: columns(:)
    integer :: choices,i
    choices=merge(1,0,allocated(branch%columns))+merge(1,0,allocated(branch%mask))+ &
      merge(1,0,allocated(branch%column_names))+merge(1,0,associated(branch%selector).or.associated(branch%selector_csr))
    call require(choices==1,'ColumnTransformer requires exactly one column selector per branch')
    if(allocated(branch%columns)) then
      columns=branch%columns
    else if(allocated(branch%mask)) then
      call require(size(branch%mask)==size(x,2),'ColumnTransformer mask width mismatch')
      columns=pack([(i,i=1,size(x,2))],branch%mask)
    else if(allocated(branch%column_names)) then
      call require(has_names,'ColumnTransformer named selection requires feature names')
      allocate(columns(size(branch%column_names)))
      do i=1,size(columns)
        call require(allocated(branch%column_names(i)%text),'ColumnTransformer selected name is unallocated')
        columns(i)=find_name(names,branch%column_names(i)%text)
      end do
    else
      call require(associated(branch%selector),'ColumnTransformer selector does not accept dense input')
      call branch%selector(x,names,columns)
      call require(allocated(columns),'ColumnTransformer selector returned unallocated indices')
    end if
    call require(all(columns>=1).and.all(columns<=size(x,2)),'ColumnTransformer column index out of bounds')
  end function
  subroutine clear_selector(branch)
    type(transformer_branch), intent(inout) :: branch
    if(allocated(branch%mask)) deallocate(branch%mask)
    if(allocated(branch%column_names)) deallocate(branch%column_names)
    nullify(branch%selector,branch%selector_csr)
  end subroutine
  function selected_columns_csr(branch,x,names,has_names)result(columns)
    type(transformer_branch),intent(in)::branch
    type(csr_matrix),intent(in)::x
    type(feature_string),intent(in)::names(:)
    logical,intent(in)::has_names
    integer,allocatable::columns(:)
    integer::choices,i
    choices=merge(1,0,allocated(branch%columns))+merge(1,0,allocated(branch%mask))+ &
      merge(1,0,allocated(branch%column_names))+merge(1,0,associated(branch%selector).or.associated(branch%selector_csr))
    call require(choices==1,'ColumnTransformer requires exactly one column selector per branch')
    if(allocated(branch%columns))then
      columns=branch%columns
    else if(allocated(branch%mask))then
      call require(size(branch%mask)==x%n_cols,'ColumnTransformer mask width mismatch')
      columns=pack([(i,i=1,x%n_cols)],branch%mask)
    else if(allocated(branch%column_names))then
      call require(has_names,'ColumnTransformer named selection requires feature names')
      allocate(columns(size(branch%column_names)))
      do i=1,size(columns)
        call require(allocated(branch%column_names(i)%text),'ColumnTransformer selected name is unallocated')
        columns(i)=find_name(names,branch%column_names(i)%text)
      end do
    else
      call require(associated(branch%selector_csr),'ColumnTransformer selector does not accept CSR input')
      call branch%selector_csr(x,names,columns)
      call require(allocated(columns),'ColumnTransformer selector returned unallocated indices')
    end if
    call require(all(columns>=1).and.all(columns<=x%n_cols),'ColumnTransformer column index out of bounds')
  end function
  function column_gather(x,columns)result(z)
    type(csr_matrix),intent(in)::x
    integer,intent(in)::columns(:)
    type(csr_matrix)::z
    z=csr_columns(x,columns,'ColumnTransformer')
  end function
  logical function column_sparse_choice(blocks,threshold)result(sparse)
    type(composition_matrix),intent(in)::blocks(:)
    real(dp),intent(in)::threshold
    integer(int64)::stored,total,entries
    integer::i
    sparse=.false.;stored=0;total=0
    do i=1,size(blocks)
      if(.not.allocated(blocks(i)%dense).and..not.allocated(blocks(i)%sparse))cycle
      entries=int(blocks(i)%n_rows(),int64)*blocks(i)%n_cols();total=total+entries
      if(allocated(blocks(i)%sparse))then
        stored=stored+blocks(i)%sparse%nnz();sparse=.true.
      else
        stored=stored+entries
      end if
    end do
    if(.not.sparse)return
    call require(total>0,'ColumnTransformer sparse density has zero total size')
    sparse=real(stored,dp)/real(total,dp)<threshold
  end function
  function column_stack(blocks,n,sparse)result(z)
    type(composition_matrix),intent(in)::blocks(:)
    integer,intent(in)::n
    logical,intent(in)::sparse
    type(composition_matrix)::z
    type(composition_matrix),allocatable::dense_blocks(:)
    integer::i
    logical::all_dense
    if(sparse)then
      all_dense=.true.
      do i=1,size(blocks)
        if(.not.allocated(blocks(i)%dense).and..not.allocated(blocks(i)%sparse))cycle
        call require(blocks(i)%n_rows()>0.and.blocks(i)%n_cols()>0,'ColumnTransformer sparse output requires nonempty branches')
        if(allocated(blocks(i)%sparse))all_dense=.false.
      end do
      ! SciPy hstack's object-block conversion rejects an all-ndarray list here.
      call require(.not.all_dense,'ColumnTransformer sparse stack of dense branches is unsupported')
      z=mixed_stack(blocks,n)
    else
      allocate(dense_blocks(size(blocks)))
      do i=1,size(blocks)
        if(.not.allocated(blocks(i)%dense).and..not.allocated(blocks(i)%sparse))cycle
        dense_blocks(i)%dense=blocks(i)%to_dense()
      end do
      z=mixed_stack(dense_blocks,n)
    end if
  end function
  recursive function column_build(self,n_rows,p,feature_names,x_dense,x_csr)result(z)
    class(column_transformer),intent(inout)::self
    integer,intent(in)::n_rows,p
    type(feature_string),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::x_dense(:,:)
    type(csr_matrix),optional,intent(in)::x_csr
    type(composition_matrix)::z
    type(composition_matrix),allocatable::blocks(:)
    type(transformer_branch),allocatable::fitted(:)
    type(feature_string),allocatable::names(:),local_names(:)
    type(csr_matrix)::selected
    type(function_transformer)::identity
    class(*),allocatable::cloned
    integer,allocatable::columns(:),rest(:)
    logical,allocatable::used(:)
    integer::n,i,j,width
    integer(int64)::start
    self%fitted_=.false.
    call require(ieee_is_finite(self%sparse_threshold),'ColumnTransformer sparse_threshold must be finite')
    call require(self%sparse_threshold>=0.and.self%sparse_threshold<=1,'ColumnTransformer sparse_threshold must be in [0,1]')
    if(.not.allocated(self%transformers))allocate(self%transformers(0))
    call validate_branches(self%transformers,.true.);call validate_branch(self%remainder)
    call record_names(self%feature_names_in_,p,feature_names)
    names=input_names(p,stored=self%feature_names_in_);self%n_features_in_=p
    allocate(used(p));used=.false.;n=size(self%transformers);allocate(fitted(n+1),blocks(n+1))
    do i=1,n
      fitted(i)=self%transformers(i)
      if(present(x_dense))then
        columns=selected_columns(self%transformers(i),x_dense,names,present(feature_names))
      else
        columns=selected_columns_csr(self%transformers(i),x_csr,names,present(feature_names))
      end if
      fitted(i)%columns=columns;call clear_selector(fitted(i));used(columns)=.true.
    end do
    rest=pack([(j,j=1,p)],.not.used)
    fitted(n+1)=self%remainder;fitted(n+1)%name='remainder';fitted(n+1)%columns=rest
    call clear_selector(fitted(n+1));if(size(rest)>0)n=n+1
    start=1
    do i=1,n
      fitted(i)%output_start_=1;fitted(i)%output_stop_=0
      if(fitted(i)%action=='drop'.or.size(fitted(i)%columns)==0)cycle
      columns=fitted(i)%columns;local_names=names(columns)
      if(fitted(i)%action=='passthrough')then
        identity%feature_names_out='one-to-one'
        if(allocated(fitted(i)%model))deallocate(fitted(i)%model)
        allocate(fitted(i)%model,source=identity);fitted(i)%action='transform'
      else
        call clone_model(fitted(i)%model,cloned);call move_alloc(cloned,fitted(i)%model)
      end if
      if(present(x_dense))then
        if(present(feature_names))then
          blocks(i)=mixed_fit_model(fitted(i)%model,x_dense(:,columns),local_names)
        else
          blocks(i)=mixed_fit_model(fitted(i)%model,x_dense(:,columns))
        end if
      else
        selected=column_gather(x_csr,columns)
        if(present(feature_names))then
          blocks(i)=sparse_fit_map(fitted(i)%model,selected,local_names)
        else
          blocks(i)=sparse_fit_map(fitted(i)%model,selected)
        end if
      end if
      call mixed_scale(blocks(i),fitted(i)%weight);width=blocks(i)%n_cols()
      call require(start+int(width,int64)<=int(huge(1),int64),'composition output width exceeds integer range')
      fitted(i)%output_start_=int(start);fitted(i)%output_stop_=int(start+width-1);start=start+width
    end do
    self%transformers_=fitted(:n);self%sparse_output_=column_sparse_choice(blocks,self%sparse_threshold)
    z=column_stack(blocks,n_rows,self%sparse_output_);self%n_features_out_=z%n_cols();self%fitted_=.true.
  end function
  recursive function column_query(self,n_rows,p,feature_names,x_dense,x_csr)result(z)
    class(column_transformer),intent(in)::self
    integer,intent(in)::n_rows,p
    type(feature_string),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::x_dense(:,:)
    type(csr_matrix),optional,intent(in)::x_csr
    type(composition_matrix)::z
    type(composition_matrix),allocatable::blocks(:)
    type(feature_string),allocatable::query_names(:)
    type(csr_matrix)::selected
    integer,allocatable::columns(:)
    integer::i,j
    real(dp)::weight
    call require(self%fitted_,'ColumnTransformer is not fitted')
    if(present(feature_names).and.allocated(self%feature_names_in_))then
      query_names=input_names(p,feature_names)
    else
      call require(p==self%n_features_in_,'ColumnTransformer query feature width mismatch')
    end if
    allocate(blocks(size(self%transformers_)))
    do i=1,size(blocks)
      associate(branch=>self%transformers_(i))
        if(branch%action=='drop'.or.size(branch%columns)==0)cycle
        columns=branch%columns
        if(allocated(query_names))then
          do j=1,size(columns)
            columns(j)=find_name(query_names,self%feature_names_in_(branch%columns(j))%text)
          end do
        end if
        if(present(x_dense))then
          blocks(i)=mixed_transform_model(branch%model,x_dense(:,columns))
        else
          selected=column_gather(x_csr,columns);blocks(i)=sparse_transform_model(branch%model,selected)
        end if
        weight=self%remainder%weight
        if(i<=size(self%transformers))weight=self%transformers(i)%weight
        call mixed_scale(blocks(i),weight)
      end associate
    end do
    z=column_stack(blocks,n_rows,self%sparse_output_)
  end function
  subroutine scale_block(block,weight)
    real(dp), intent(inout) :: block(:,:)
    real(dp), intent(in) :: weight
    integer :: i,j
    do j=1,size(block,2)
      do i=1,size(block,1)
        block(i,j)=ieee_product(block(i,j),weight)
      end do
    end do
  end subroutine
  function concatenate(blocks,n) result(z)
    type(matrix_block), intent(in) :: blocks(:)
    integer, intent(in) :: n
    real(dp), allocatable :: z(:,:)
    integer :: i,start,width,total,rows
    total=0;rows=-1
    do i=1,size(blocks)
      if(.not.allocated(blocks(i)%values)) cycle
      total=total+size(blocks(i)%values,2)
      if(rows<0) rows=size(blocks(i)%values,1)
      call require(size(blocks(i)%values,1)==rows,'composition branch sample counts differ')
    end do
    if(rows<0) rows=n
    allocate(z(rows,total));start=1
    do i=1,size(blocks)
      if(.not.allocated(blocks(i)%values)) cycle
      width=size(blocks(i)%values,2);z(:,start:start+width-1)=blocks(i)%values;start=start+width
    end do
  end function
  recursive subroutine column_fit(self,x,feature_names)
    class(column_transformer),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    type(feature_string),optional,intent(in)::feature_names(:)
    type(composition_matrix)::discarded
    discarded=self%fit_transform_mixed(x,feature_names)
  end subroutine
  recursive subroutine column_fit_csr(self,x,feature_names)
    class(column_transformer),intent(inout)::self
    type(csr_matrix),intent(in)::x
    type(feature_string),optional,intent(in)::feature_names(:)
    type(composition_matrix)::discarded
    discarded=self%fit_transform_mixed(x,feature_names)
  end subroutine
  recursive function column_fit_transform(self,x,feature_names)result(z)
    class(column_transformer),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    type(feature_string),optional,intent(in)::feature_names(:)
    real(dp),allocatable::z(:,:)
    type(composition_matrix)::result
    result=self%fit_transform_mixed(x,feature_names)
    call require(allocated(result%dense),'ColumnTransformer sparse result requires fit_transform_mixed')
    call move_alloc(result%dense,z)
  end function
  recursive function column_transform(self,x,feature_names)result(z)
    class(column_transformer),intent(in)::self
    real(dp),intent(in)::x(:,:)
    type(feature_string),optional,intent(in)::feature_names(:)
    real(dp),allocatable::z(:,:)
    type(composition_matrix)::result
    result=self%transform_mixed(x,feature_names)
    call require(allocated(result%dense),'ColumnTransformer sparse result requires transform_mixed')
    call move_alloc(result%dense,z)
  end function
  recursive function column_mixed_fit_dense(self,x,feature_names)result(z)
    class(column_transformer),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    type(feature_string),optional,intent(in)::feature_names(:)
    type(composition_matrix)::z
    z=column_build(self,size(x,1),size(x,2),feature_names,x_dense=x)
  end function
  recursive function column_mixed_fit_csr(self,x,feature_names)result(z)
    class(column_transformer),intent(inout)::self
    type(csr_matrix),intent(in)::x
    type(feature_string),optional,intent(in)::feature_names(:)
    type(composition_matrix)::z
    call x%validate();z=column_build(self,x%n_rows,x%n_cols,feature_names,x_csr=x)
  end function
  recursive function column_mixed_dense(self,x,feature_names)result(z)
    class(column_transformer),intent(in)::self
    real(dp),intent(in)::x(:,:)
    type(feature_string),optional,intent(in)::feature_names(:)
    type(composition_matrix)::z
    z=column_query(self,size(x,1),size(x,2),feature_names,x_dense=x)
  end function
  recursive function column_mixed_csr(self,x,feature_names)result(z)
    class(column_transformer),intent(in)::self
    type(csr_matrix),intent(in)::x
    type(feature_string),optional,intent(in)::feature_names(:)
    type(composition_matrix)::z
    call x%validate();z=column_query(self,x%n_rows,x%n_cols,feature_names,x_csr=x)
  end function
  integer function column_named_index(self,name) result(found)
    class(column_transformer), intent(in) :: self
    character(*), intent(in) :: name
    integer :: i
    call require(self%fitted_,'ColumnTransformer is not fitted');found=0
    do i=1,size(self%transformers_)
      if(same_name(self%transformers_(i)%name,name)) found=i
    end do
  end function
  function column_output_indices(self,name) result(indices)
    class(column_transformer), intent(in) :: self
    character(*), intent(in) :: name
    integer, allocatable :: indices(:)
    integer :: i,j
    i=self%named_transformer_index(name)
    if(i==0) then
      call require(same_name(name,'remainder'),'ColumnTransformer unknown branch name')
      allocate(indices(0))
    else
      indices=[(j,j=self%transformers_(i)%output_start_,self%transformers_(i)%output_stop_)]
    end if
  end function
  function prefixed_names(branch_name,names,verbose) result(output)
    character(*), intent(in) :: branch_name
    type(feature_string), intent(in) :: names(:)
    logical, intent(in) :: verbose
    type(feature_string), allocatable :: output(:)
    integer :: i
    output=names
    do i=1,size(output)
      call require(allocated(output(i)%text),'composition output feature name is unallocated')
      if(verbose) output(i)%text=branch_name//'__'//output(i)%text
    end do
  end function
  subroutine unique_output_names(names,verbose)
    type(feature_string), intent(in) :: names(:)
    logical, intent(in) :: verbose
    integer :: i,j
    if(verbose) return
    do i=1,size(names)
      do j=1,i-1
        call require(.not.same_name(names(i)%text,names(j)%text),'composition output feature names are not unique')
      end do
    end do
  end subroutine
  recursive function column_names(self,input_features) result(output)
    class(column_transformer), intent(in) :: self
    type(feature_string), optional, intent(in) :: input_features(:)
    type(feature_string), allocatable :: output(:),names(:),local(:)
    integer :: i,j
    call require(self%fitted_,'ColumnTransformer is not fitted')
    names=input_names(self%n_features_in_,input_features,self%feature_names_in_)
    allocate(output(0))
    do i=1,size(self%transformers_)
      associate(branch=>self%transformers_(i))
        if(branch%action=='drop'.or.size(branch%columns)==0) cycle
        local=model_names(branch%model,names(branch%columns))
        if(associated(self%name_formatter)) then
          do j=1,size(local)
            call require(allocated(local(j)%text),'composition output feature name is unallocated')
            local(j)%text=self%name_formatter(branch%name,local(j)%text)
          end do
        else
          local=prefixed_names(branch%name,local,self%verbose_feature_names_out)
        end if
        output=[output,local]
      end associate
    end do
    call unique_output_names(output,self%verbose_feature_names_out.or.associated(self%name_formatter))
  end function
  recursive subroutine union_fit(self,x,feature_names)
    class(feature_union), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    type(feature_string), optional, intent(in) :: feature_names(:)
    integer :: i
    type(function_transformer) :: identity
    self%fitted_=.false.
    if(.not.allocated(self%transformer_list)) allocate(self%transformer_list(0))
    call validate_branches(self%transformer_list,.false.)
    call record_names(self%feature_names_in_,size(x,2),feature_names);self%n_features_in_=size(x,2)
    do i=1,size(self%transformer_list)
      associate(branch=>self%transformer_list(i))
        if(branch%action=='drop') cycle
        if(branch%action=='passthrough') then
          identity%feature_names_out='one-to-one'
          if(allocated(branch%model)) deallocate(branch%model)
          allocate(branch%model,source=identity);branch%action='transform'
        end if
        call fit_model(branch%model,x,feature_names)
      end associate
    end do
    self%n_features_out_=-1;self%fitted_=.true.
  end subroutine
  recursive function union_fit_transform(self,x,feature_names) result(z)
    class(feature_union),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    type(feature_string),optional,intent(in)::feature_names(:)
    real(dp),allocatable::z(:,:)
    type(composition_matrix)::result
    result=self%fit_transform_mixed(x,feature_names)
    call require(allocated(result%dense),'FeatureUnion sparse result requires fit_transform_mixed')
    call move_alloc(result%dense,z)
  end function
  recursive function union_transform(self,x) result(z)
    class(feature_union),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::z(:,:)
    type(composition_matrix)::result
    result=self%transform_mixed(x)
    call require(allocated(result%dense),'FeatureUnion sparse result requires transform_mixed')
    call move_alloc(result%dense,z)
  end function
  recursive function union_names(self,input_features) result(output)
    class(feature_union), intent(in) :: self
    type(feature_string), optional, intent(in) :: input_features(:)
    type(feature_string), allocatable :: output(:),names(:),local(:)
    integer :: i
    call require(self%fitted_,'FeatureUnion is not fitted')
    names=input_names(self%n_features_in_,input_features,self%feature_names_in_);allocate(output(0))
    do i=1,size(self%transformer_list)
      associate(branch=>self%transformer_list(i))
        if(branch%action=='drop') cycle
        local=model_names(branch%model,names)
        local=prefixed_names(branch%name,local,self%verbose_feature_names_out);output=[output,local]
      end associate
    end do
    call unique_output_names(output,self%verbose_feature_names_out)
  end function

  recursive function mutable_transform_model(model,x)result(z)
    class(*),intent(inout)::model
    type(composition_matrix),intent(in)::x
    type(composition_matrix)::z
    select type(model)
    type is(iterative_imputer)
      call require(allocated(x%dense),'IterativeImputer requires dense input')
      z%dense=model%transform(x%dense)
    type is(feature_union)
      if(allocated(x%dense))then
        z=model%transform_mixed_mutable(x%dense)
      else
        z=model%transform_mixed_mutable(x%sparse)
      end if
    type is(column_transformer)
      if(allocated(x%dense))then
        z=model%transform_mixed_mutable(x%dense)
      else
        z=model%transform_mixed_mutable(x%sparse)
      end if
    class is(dense_transformer)
      z=model%map_storage_mutable(x)
    class default
      if(allocated(x%dense))then
        z=mixed_transform_model(model,x%dense)
      else
        z=sparse_transform_model(model,x%sparse)
      end if
    end select
  end function
  recursive function union_mutable_dense(self,x)result(z)
    class(feature_union),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    type(composition_matrix)::input,z
    type(composition_matrix),allocatable::blocks(:)
    integer::i
    call require(self%fitted_,'FeatureUnion is not fitted')
    allocate(blocks(size(self%transformer_list)))
    do i=1,size(blocks)
      associate(branch=>self%transformer_list(i))
        if(branch%action=='drop')cycle
        input%dense=x;blocks(i)=mutable_transform_model(branch%model,input);call mixed_scale(blocks(i),branch%weight)
      end associate
    end do
    z=mixed_stack(blocks,size(x,1))
  end function
  recursive function union_mutable_csr(self,x)result(z)
    class(feature_union),intent(inout)::self
    type(csr_matrix),intent(in)::x
    type(composition_matrix)::input,z
    type(composition_matrix),allocatable::blocks(:)
    integer::i
    call require(self%fitted_,'FeatureUnion is not fitted');call x%validate()
    allocate(blocks(size(self%transformer_list)))
    do i=1,size(blocks)
      associate(branch=>self%transformer_list(i))
        if(branch%action=='drop')cycle
        input%sparse=x;blocks(i)=mutable_transform_model(branch%model,input);call mixed_scale(blocks(i),branch%weight)
      end associate
    end do
    z=mixed_stack(blocks,x%n_rows)
  end function
  recursive function column_query_mutable(self,n_rows,p,feature_names,x_dense,x_csr)result(z)
    class(column_transformer),intent(inout)::self
    integer,intent(in)::n_rows,p
    type(feature_string),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::x_dense(:,:)
    type(csr_matrix),optional,intent(in)::x_csr
    type(composition_matrix)::input,z
    type(composition_matrix),allocatable::blocks(:)
    type(feature_string),allocatable::query_names(:)
    type(csr_matrix)::selected
    integer,allocatable::columns(:)
    integer::i,j
    real(dp)::weight
    call require(self%fitted_,'ColumnTransformer is not fitted')
    if(present(feature_names).and.allocated(self%feature_names_in_))then
      query_names=input_names(p,feature_names)
    else
      call require(p==self%n_features_in_,'ColumnTransformer query feature width mismatch')
    end if
    allocate(blocks(size(self%transformers_)))
    do i=1,size(blocks)
      associate(branch=>self%transformers_(i))
        if(branch%action=='drop'.or.size(branch%columns)==0)cycle
        columns=branch%columns
        if(allocated(query_names))then
          do j=1,size(columns)
            columns(j)=find_name(query_names,self%feature_names_in_(branch%columns(j))%text)
          end do
        end if
        if(present(x_dense))then
          input%dense=x_dense(:,columns);blocks(i)=mutable_transform_model(branch%model,input)
        else
          selected=column_gather(x_csr,columns);input%sparse=selected;blocks(i)=mutable_transform_model(branch%model,input)
        end if
        weight=self%remainder%weight
        if(i<=size(self%transformers))weight=self%transformers(i)%weight
        call mixed_scale(blocks(i),weight)
      end associate
    end do
    z=column_stack(blocks,n_rows,self%sparse_output_)
  end function
  recursive function column_mutable_dense(self,x,feature_names)result(z)
    class(column_transformer),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    type(feature_string),optional,intent(in)::feature_names(:)
    type(composition_matrix)::input,z
    z=column_query_mutable(self,size(x,1),size(x,2),feature_names,x_dense=x)
  end function
  recursive function column_mutable_csr(self,x,feature_names)result(z)
    class(column_transformer),intent(inout)::self
    type(csr_matrix),intent(in)::x
    type(feature_string),optional,intent(in)::feature_names(:)
    type(composition_matrix)::input,z
    call x%validate();z=column_query_mutable(self,x%n_rows,x%n_cols,feature_names,x_csr=x)
  end function
  recursive function column_transform_mutable(self,x,feature_names)result(z)
    class(column_transformer),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    type(feature_string),optional,intent(in)::feature_names(:)
    real(dp),allocatable::z(:,:)
    type(composition_matrix)::mapped
    mapped=self%transform_mixed_mutable(x,feature_names)
    call require(allocated(mapped%dense),'mutable sparse composition output requires transform_mixed_mutable')
    call move_alloc(mapped%dense,z)
  end function
  recursive function union_transform_mutable(self,x)result(z)
    class(feature_union),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::z(:,:)
    type(composition_matrix)::mapped
    mapped=self%transform_mixed_mutable(x)
    call require(allocated(mapped%dense),'mutable sparse composition output requires transform_mixed_mutable')
    call move_alloc(mapped%dense,z)
  end function
end module
