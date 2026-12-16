! Internal sklearn 1.6.1 decomposition constructor/search adapters.
! Typed parameter storage and fresh-state integration are original MIT code.
! Numerical estimator implementations and upstream notices are unchanged.
module sklearn_decomposition_search
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 use sklearn_random_projection,only:gaussian_random_projection,sparse_random_projection
 use sklearn_locally_linear,only:locally_linear_embedding
 use sklearn_manifold,only:isomap,neighbor_metric_parameters
 use sklearn_common,only:dp,require
 use sklearn_parameter_space,only:parameter_value
 use sklearn_decomposition,only:incremental_pca,fast_ica,factor_analysis,kernel_pca,nmf,mini_batch_nmf, &
  latent_dirichlet_allocation,sparse_pca,mini_batch_sparse_pca,dictionary_learning, &
  mini_batch_dictionary_learning,sparse_coder
 implicit none
 private
 public::set_decomposition_parameter,reset_decomposition_fit
contains
 subroutine reset_decomposition_fit(model,handled)
  class(*),intent(inout)::model
  logical,intent(out)::handled
  handled=.true.
  select type(model)
  class is(gaussian_random_projection)
   call model%bridge_reset()
  type is(incremental_pca)
   block
    type(incremental_pca)::fresh
    fresh%n_components=model%n_components
    fresh%batch_size=model%batch_size
    fresh%whiten=model%whiten
    model=fresh
   end block
  type is(fast_ica)
   block
    type(fast_ica)::fresh
    fresh%n_components=model%n_components
    fresh%max_iter=model%max_iter
    fresh%random_state=model%random_state
    fresh%algorithm=model%algorithm
    fresh%whiten=model%whiten
    fresh%fun=model%fun
    fresh%whiten_solver=model%whiten_solver
    fresh%tol=model%tol
    fresh%alpha=model%alpha
    if(allocated(model%w_init))fresh%w_init=model%w_init
    fresh%contrast_proc=>model%contrast_proc
    model=fresh
   end block
  type is(factor_analysis)
   block
    type(factor_analysis)::fresh
    fresh%n_components=model%n_components
    fresh%max_iter=model%max_iter
    fresh%tol=model%tol
    fresh%rotation=model%rotation
    fresh%svd_method=model%svd_method
    fresh%iterated_power=model%iterated_power
    fresh%random_state=model%random_state
    if(allocated(model%noise_variance_init))fresh%noise_variance_init=model%noise_variance_init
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
  type is(kernel_pca)
   block
    type(kernel_pca)::fresh
    fresh%n_components=model%n_components
    fresh%degree=model%degree
    fresh%iterated_power=model%iterated_power
    fresh%random_state=model%random_state
    fresh%max_iter=model%max_iter
    fresh%tol=model%tol
    fresh%gamma=model%gamma
    fresh%coef0=model%coef0
    fresh%alpha=model%alpha
    fresh%remove_zero_eig=model%remove_zero_eig
    fresh%fit_inverse_transform=model%fit_inverse_transform
    fresh%eigen_solver=model%eigen_solver
    fresh%kernel=model%kernel
    fresh%kernel_function=>model%kernel_function
    model=fresh
   end block
  type is(nmf)
   block
    type(nmf)::fresh
    fresh%n_components=model%n_components
    fresh%max_iter=model%max_iter
    fresh%random_state=model%random_state
    fresh%tol=model%tol
    fresh%alpha_w=model%alpha_w
    fresh%alpha_h=model%alpha_h
    fresh%l1_ratio=model%l1_ratio
    fresh%beta_loss=model%beta_loss
    fresh%shuffle=model%shuffle
    fresh%solver=model%solver
    fresh%init=model%init
    model=fresh
   end block
  type is(mini_batch_nmf)
   block
    type(mini_batch_nmf)::fresh
    fresh%n_components=model%n_components
    fresh%batch_size=model%batch_size
    fresh%max_iter=model%max_iter
    fresh%random_state=model%random_state
    fresh%max_no_improvement=model%max_no_improvement
    fresh%fresh_restarts_max_iter=model%fresh_restarts_max_iter
    fresh%transform_max_iter=model%transform_max_iter
    fresh%beta_loss=model%beta_loss
    fresh%tol=model%tol
    fresh%alpha_w=model%alpha_w
    fresh%alpha_h=model%alpha_h
    fresh%l1_ratio=model%l1_ratio
    fresh%forget_factor=model%forget_factor
    fresh%fresh_restarts=model%fresh_restarts
    fresh%init=model%init
    model=fresh
   end block
  type is(latent_dirichlet_allocation)
   block
    type(latent_dirichlet_allocation)::fresh
    fresh%n_components=model%n_components
    fresh%max_iter=model%max_iter
    fresh%batch_size=model%batch_size
    fresh%evaluate_every=model%evaluate_every
    fresh%max_doc_update_iter=model%max_doc_update_iter
    fresh%random_state=model%random_state
    fresh%doc_topic_prior=model%doc_topic_prior
    fresh%topic_word_prior=model%topic_word_prior
    fresh%learning_decay=model%learning_decay
    fresh%learning_offset=model%learning_offset
    fresh%total_samples=model%total_samples
    fresh%perp_tol=model%perp_tol
    fresh%mean_change_tol=model%mean_change_tol
    fresh%learning_method=model%learning_method
    model=fresh
   end block
  type is(sparse_pca)
   block
    type(sparse_pca)::fresh
    fresh%n_components=model%n_components
    fresh%max_iter=model%max_iter
    fresh%random_state=model%random_state
    fresh%alpha=model%alpha
    fresh%ridge_alpha=model%ridge_alpha
    fresh%tol=model%tol
    fresh%method=model%method
    if(allocated(model%u_init))fresh%u_init=model%u_init
    if(allocated(model%v_init))fresh%v_init=model%v_init
    model=fresh
   end block
  type is(mini_batch_sparse_pca)
   block
    type(mini_batch_sparse_pca)::fresh
    fresh%n_components=model%n_components
    fresh%batch_size=model%batch_size
    fresh%max_iter=model%max_iter
    fresh%max_no_improvement=model%max_no_improvement
    fresh%random_state=model%random_state
    fresh%alpha=model%alpha
    fresh%ridge_alpha=model%ridge_alpha
    fresh%tol=model%tol
    fresh%method=model%method
    fresh%shuffle=model%shuffle
    model=fresh
   end block
  type is(dictionary_learning)
   block
    type(dictionary_learning)::fresh
    fresh%n_components=model%n_components
    fresh%max_iter=model%max_iter
    fresh%random_state=model%random_state
    fresh%alpha=model%alpha
    fresh%tol=model%tol
    fresh%fit_algorithm=model%fit_algorithm
    fresh%positive_dict=model%positive_dict
    fresh%transform_algorithm=model%transform_algorithm
    fresh%transform_n_nonzero_coefs=model%transform_n_nonzero_coefs
    fresh%transform_max_iter=model%transform_max_iter
    fresh%transform_alpha=model%transform_alpha
    fresh%split_sign=model%split_sign
    fresh%positive_code=model%positive_code
    if(allocated(model%dict_init))fresh%dict_init=model%dict_init
    if(allocated(model%code_init))fresh%code_init=model%code_init
    fresh%callback=>model%callback
    model=fresh
   end block
  type is(mini_batch_dictionary_learning)
   block
    type(mini_batch_dictionary_learning)::fresh
    fresh%n_components=model%n_components
    fresh%batch_size=model%batch_size
    fresh%random_state=model%random_state
    fresh%max_iter=model%max_iter
    fresh%max_no_improvement=model%max_no_improvement
    fresh%alpha=model%alpha
    fresh%tol=model%tol
    fresh%fit_algorithm=model%fit_algorithm
    fresh%positive_dict=model%positive_dict
    fresh%shuffle=model%shuffle
    fresh%transform_algorithm=model%transform_algorithm
    fresh%transform_n_nonzero_coefs=model%transform_n_nonzero_coefs
    fresh%transform_max_iter=model%transform_max_iter
    fresh%transform_alpha=model%transform_alpha
    fresh%split_sign=model%split_sign
    fresh%positive_code=model%positive_code
    if(allocated(model%dict_init))fresh%dict_init=model%dict_init
    fresh%callback=>model%callback
    model=fresh
   end block
  type is(sparse_coder)
   block
    type(sparse_coder)::fresh
    fresh%transform_algorithm=model%transform_algorithm
    fresh%transform_n_nonzero_coefs=model%transform_n_nonzero_coefs
    fresh%transform_max_iter=model%transform_max_iter
    fresh%transform_alpha=model%transform_alpha
    fresh%split_sign=model%split_sign
    fresh%positive_code=model%positive_code
    if(allocated(model%dictionary))fresh%dictionary=model%dictionary
    model=fresh
   end block
  class default
   handled=.false.
  end select
 end subroutine
 subroutine set_decomposition_parameter(model,name,value,handled)
  class(*),intent(inout)::model
  character(*),intent(in)::name
  type(parameter_value),intent(in)::value
  logical,intent(out)::handled
  logical::known
  handled=.true.;known=.true.
  select type(model)
  class is(gaussian_random_projection)
   select case(name)
   case('n_components')
    if(value%kind==4)then
     call require(value%as_text()=='auto','projection n_components text must be auto');model%n_components=0
    else
     model%n_components=value%as_integer();call require(model%n_components>0,'projection n_components parameter must be positive or auto')
    end if
   case('eps');model%eps=value%as_real()
   case('random_state');model%random_state=value%as_integer()
   case('compute_inverse_components');model%compute_inverse_components=value%as_logical()
   case('density')
    select type(model)
    class is(sparse_random_projection)
     if(value%kind==4)then
      call require(value%as_text()=='auto','projection density text must be auto');model%density=-1
     else
      model%density=value%as_real();call require(ieee_is_finite(model%density),'projection density parameter must be finite')
      call require(model%density>0.and.model%density<=1,'projection density parameter must be in (0,1] or auto')
     end if
    class default;known=.false.
    end select
   case('dense_output')
    select type(model)
    class is(sparse_random_projection);model%dense_output=value%as_logical()
    class default;known=.false.
    end select
   case default;known=.false.
   end select
  type is(incremental_pca)
   select case(name)
   case('n_components')
    model%n_components=component_count(value,0,1)
   case('batch_size')
    model%batch_size=optional_integer(value,0)
   case('whiten')
    model%whiten=value%as_logical()
   case default
    known=.false.
   end select
  type is(fast_ica)
   select case(name)
   case('n_components')
    model%n_components=component_count(value,0,1)
   case('max_iter')
    model%max_iter=value%as_integer()
   case('random_state')
    model%random_state=value%as_integer()
   case('algorithm')
    model%algorithm=text_value(value,len(model%algorithm))
   case('whiten')
    model%whiten=ica_whiten(value)
   case('fun')
    model%fun=text_value(value,len(model%fun));nullify(model%contrast_proc)
   case('whiten_solver')
    model%whiten_solver=text_value(value,len(model%whiten_solver))
   case('tol')
    model%tol=value%as_real()
   case default
    known=.false.
   end select
  type is(factor_analysis)
   select case(name)
   case('n_components')
    model%n_components=component_count(value,-1,0)
   case('max_iter')
    model%max_iter=value%as_integer()
   case('tol')
    model%tol=value%as_real()
   case('rotation')
    model%rotation=optional_text(value,'none',len(model%rotation))
   case('svd_method')
    model%svd_method=text_value(value,len(model%svd_method))
   case('iterated_power')
    model%iterated_power=value%as_integer()
   case('random_state')
    model%random_state=value%as_integer()
   case('noise_variance_init')
    if(allocated(model%noise_variance_init))deallocate(model%noise_variance_init)
    if(value%kind/=5)model%noise_variance_init=value%as_real_vector()
   case default
    known=.false.
   end select
  type is(locally_linear_embedding)
   select case(name)
   case('neighbors_algorithm')
    model%neighbors_algorithm=text_value(value,len(model%neighbors_algorithm))
   case('n_neighbors')
    model%n_neighbors=value%as_integer()
   case('n_components')
    model%n_components=value%as_integer()
   case('reg')
    model%reg=value%as_real()
   case('method')
    model%method=text_value(value,len(model%method))
   case('hessian_tol')
    model%hessian_tol=value%as_real()
   case('modified_tol')
    model%modified_tol=value%as_real()
   case('eigen_solver')
    model%eigen_solver=text_value(value,len(model%eigen_solver))
   case('tol')
    model%tol=value%as_real()
   case('max_iter')
    model%max_iter=value%as_integer()
   case('random_state')
    model%random_state=value%as_integer()
   case default
    known=.false.
   end select
  type is(isomap)
   select case(name)
   case('neighbors_algorithm')
    model%neighbors_algorithm=text_value(value,len(model%neighbors_algorithm))
   case('n_neighbors')
    model%n_neighbors=optional_integer(value,0)
   case('n_components')
    model%n_components=value%as_integer()
   case('radius')
    model%radius=optional_real(value,-1._dp)
   case('eigen_solver')
    model%eigen_solver=text_value(value,len(model%eigen_solver))
   case('tol')
    model%tol=value%as_real()
   case('max_iter')
    model%max_iter=optional_integer(value,0)
   case('path_method')
    model%path_method=text_value(value,len(model%path_method))
   case('metric_params')
    if(value%kind==5)then
     model%metric_params=neighbor_metric_parameters()
    else
     model%metric_params=value%as_neighbor_metric_parameters()
    end if
   case('metric')
    nullify(model%metric_function)
    if(value%kind==11)then
     call require(associated(value%callback),'Isomap metric callback is unassociated')
     model%metric_function=>value%callback
    else
     model%metric=text_value(value,len(model%metric))
    end if
   case('p')
    model%p=value%as_real()
   case default
    known=.false.
   end select
  type is(kernel_pca)
   select case(name)
   case('n_components')
    model%n_components=component_count(value,0,1)
   case('degree')
    model%degree=value%as_real()
   case('iterated_power')
    model%iterated_power=auto_integer(value)
   case('random_state')
    model%random_state=value%as_integer()
   case('max_iter')
    model%max_iter=optional_integer(value,0)
   case('tol')
    model%tol=value%as_real()
   case('gamma')
    model%gamma=optional_real(value,-1._dp)
   case('coef0')
    model%coef0=value%as_real()
   case('alpha')
    model%alpha=value%as_real()
   case('remove_zero_eig')
    model%remove_zero_eig=value%as_logical()
   case('fit_inverse_transform')
    model%fit_inverse_transform=value%as_logical()
   case('eigen_solver')
    model%eigen_solver=text_value(value,len(model%eigen_solver))
   case('kernel')
    model%kernel=text_value(value,len(model%kernel));nullify(model%kernel_function)
   case default
    known=.false.
   end select
  type is(nmf)
   select case(name)
   case('n_components')
    model%n_components=nmf_count(value)
   case('max_iter')
    model%max_iter=value%as_integer()
   case('random_state')
    model%random_state=value%as_integer()
   case('tol')
    model%tol=value%as_real()
   case('alpha_W')
    model%alpha_w=value%as_real()
   case('alpha_H')
    model%alpha_h=nmf_alpha_h(value)
   case('l1_ratio')
    model%l1_ratio=value%as_real()
   case('beta_loss')
    model%beta_loss=nmf_beta(value)
   case('shuffle')
    model%shuffle=value%as_logical()
   case('solver')
    model%solver=text_value(value,len(model%solver))
   case('init')
    model%init=optional_text(value,'auto',len(model%init))
   case default
    known=.false.
   end select
  type is(mini_batch_nmf)
   select case(name)
   case('n_components')
    model%n_components=nmf_count(value)
   case('batch_size')
    model%batch_size=value%as_integer()
   case('max_iter')
    model%max_iter=value%as_integer()
   case('random_state')
    model%random_state=value%as_integer()
   case('max_no_improvement')
    model%max_no_improvement=optional_integer(value,-1)
   case('fresh_restarts_max_iter')
    model%fresh_restarts_max_iter=value%as_integer()
   case('transform_max_iter')
    model%transform_max_iter=optional_integer(value,0)
   case('beta_loss')
    model%beta_loss=nmf_beta(value)
   case('tol')
    model%tol=value%as_real()
   case('alpha_W')
    model%alpha_w=value%as_real()
   case('alpha_H')
    model%alpha_h=nmf_alpha_h(value)
   case('l1_ratio')
    model%l1_ratio=value%as_real()
   case('forget_factor')
    model%forget_factor=value%as_real()
   case('fresh_restarts')
    model%fresh_restarts=value%as_logical()
   case('init')
    model%init=optional_text(value,'auto',len(model%init))
   case default
    known=.false.
   end select
  type is(latent_dirichlet_allocation)
   select case(name)
   case('n_components')
    model%n_components=value%as_integer()
   case('max_iter')
    model%max_iter=value%as_integer()
   case('batch_size')
    model%batch_size=value%as_integer()
   case('evaluate_every')
    model%evaluate_every=value%as_integer()
   case('max_doc_update_iter')
    model%max_doc_update_iter=value%as_integer()
   case('random_state')
    model%random_state=value%as_integer()
   case('doc_topic_prior')
    model%doc_topic_prior=optional_real(value,-1._dp)
   case('topic_word_prior')
    model%topic_word_prior=optional_real(value,-1._dp)
   case('learning_decay')
    model%learning_decay=value%as_real()
   case('learning_offset')
    model%learning_offset=value%as_real()
   case('total_samples')
    model%total_samples=value%as_real()
   case('perp_tol')
    model%perp_tol=value%as_real()
   case('mean_change_tol')
    model%mean_change_tol=value%as_real()
   case('learning_method')
    model%learning_method=text_value(value,len(model%learning_method))
   case default
    known=.false.
   end select
  type is(sparse_pca)
   select case(name)
   case('n_components')
    model%n_components=component_count(value,0,1)
   case('max_iter')
    model%max_iter=value%as_integer()
   case('random_state')
    model%random_state=value%as_integer()
   case('alpha')
    model%alpha=value%as_real()
   case('ridge_alpha')
    model%ridge_alpha=value%as_real()
   case('tol')
    model%tol=value%as_real()
   case('method')
    model%method=text_value(value,len(model%method))
   case default
    known=.false.
   end select
  type is(mini_batch_sparse_pca)
   select case(name)
   case('n_components')
    model%n_components=component_count(value,0,1)
   case('batch_size')
    model%batch_size=value%as_integer()
   case('max_iter')
    model%max_iter=value%as_integer()
   case('max_no_improvement')
    model%max_no_improvement=optional_integer(value,-1)
   case('random_state')
    model%random_state=value%as_integer()
   case('alpha')
    model%alpha=value%as_real()
   case('ridge_alpha')
    model%ridge_alpha=value%as_real()
   case('tol')
    model%tol=value%as_real()
   case('method')
    model%method=text_value(value,len(model%method))
   case('shuffle')
    model%shuffle=value%as_logical()
   case default
    known=.false.
   end select
  type is(dictionary_learning)
   select case(name)
   case('n_components')
    model%n_components=component_count(value,0,1)
   case('max_iter')
    model%max_iter=value%as_integer()
   case('random_state')
    model%random_state=value%as_integer()
   case('alpha')
    model%alpha=value%as_real()
   case('tol')
    model%tol=value%as_real()
   case('fit_algorithm')
    model%fit_algorithm=text_value(value,len(model%fit_algorithm))
   case('positive_dict')
    model%positive_dict=value%as_logical()
   case('transform_algorithm')
    model%transform_algorithm=text_value(value,len(model%transform_algorithm))
   case('transform_n_nonzero_coefs')
    model%transform_n_nonzero_coefs=optional_integer(value,0)
   case('transform_max_iter')
    model%transform_max_iter=value%as_integer()
   case('transform_alpha')
    model%transform_alpha=optional_real(value,-1._dp)
   case('split_sign')
    model%split_sign=value%as_logical()
   case('positive_code')
    model%positive_code=value%as_logical()
   case default
    known=.false.
   end select
  type is(mini_batch_dictionary_learning)
   select case(name)
   case('n_components')
    model%n_components=component_count(value,0,1)
   case('batch_size')
    model%batch_size=value%as_integer()
   case('random_state')
    model%random_state=value%as_integer()
   case('max_iter')
    model%max_iter=value%as_integer()
   case('max_no_improvement')
    model%max_no_improvement=optional_integer(value,-1)
   case('alpha')
    model%alpha=value%as_real()
   case('tol')
    model%tol=value%as_real()
   case('fit_algorithm')
    model%fit_algorithm=text_value(value,len(model%fit_algorithm))
   case('positive_dict')
    model%positive_dict=value%as_logical()
   case('shuffle')
    model%shuffle=value%as_logical()
   case('transform_algorithm')
    model%transform_algorithm=text_value(value,len(model%transform_algorithm))
   case('transform_n_nonzero_coefs')
    model%transform_n_nonzero_coefs=optional_integer(value,0)
   case('transform_max_iter')
    model%transform_max_iter=value%as_integer()
   case('transform_alpha')
    model%transform_alpha=optional_real(value,-1._dp)
   case('split_sign')
    model%split_sign=value%as_logical()
   case('positive_code')
    model%positive_code=value%as_logical()
   case default
    known=.false.
   end select
  type is(sparse_coder)
   select case(name)
   case('transform_algorithm')
    model%transform_algorithm=text_value(value,len(model%transform_algorithm))
   case('transform_n_nonzero_coefs')
    model%transform_n_nonzero_coefs=optional_integer(value,0)
   case('transform_max_iter')
    model%transform_max_iter=value%as_integer()
   case('transform_alpha')
    model%transform_alpha=optional_real(value,-1._dp)
   case('split_sign')
    model%split_sign=value%as_logical()
   case('positive_code')
    model%positive_code=value%as_logical()
   case default
    known=.false.
   end select
  class default
   handled=.false.;return
  end select
  call require(known,'unsupported native decomposition search parameter: '//name)
 end subroutine
 integer function component_count(value,sentinel,minimum)result(number)
  type(parameter_value),intent(in)::value
  integer,intent(in)::sentinel,minimum
  number=sentinel
  if(value%kind/=5)then
   number=value%as_integer()
   call require(number>=minimum,'invalid decomposition component count')
  end if
 end function
 integer function optional_integer(value,sentinel)result(number)
  type(parameter_value),intent(in)::value
  integer,intent(in)::sentinel
  number=sentinel
  if(value%kind/=5)then
   number=value%as_integer()
   call require(number/=sentinel,'use param() for a None-valued decomposition option')
  end if
 end function
 real(dp)function optional_real(value,sentinel)result(number)
  type(parameter_value),intent(in)::value
  real(dp),intent(in)::sentinel
  number=sentinel
  if(value%kind/=5)then
   number=value%as_real()
   call require(number>=0,'optional decomposition real parameter must be nonnegative')
  end if
 end function
 function text_value(value,width)result(text)
  type(parameter_value),intent(in)::value
  integer,intent(in)::width
  character(:),allocatable::text
  text=value%as_text()
  call require(len_trim(text)<=width,'decomposition parameter text exceeds native field width')
 end function
 function optional_text(value,sentinel,width)result(text)
  type(parameter_value),intent(in)::value
  character(*),intent(in)::sentinel
  integer,intent(in)::width
  character(:),allocatable::text
  if(value%kind==5)then
   text=sentinel
  else
   text=text_value(value,width)
   call require(text/=sentinel,'use param() for a None-valued decomposition option')
  end if
 end function
 integer function auto_integer(value)result(number)
  type(parameter_value),intent(in)::value
  if(value%kind==4)then
   call require(value%as_text()=='auto','iterated_power text must be auto');number=-1
  else
   number=value%as_integer()
   call require(number>=0,'iterated_power numeric value must be nonnegative')
  end if
 end function
 integer function nmf_count(value)result(number)
  type(parameter_value),intent(in)::value
  if(value%kind==4)then
   call require(value%as_text()=='auto','NMF component text must be auto');number=0
  else
   number=component_count(value,0,1)
  end if
 end function
 real(dp)function nmf_beta(value)result(number)
  type(parameter_value),intent(in)::value
  if(value%kind==4)then
   select case(value%as_text())
   case('frobenius');number=2
   case('kullback-leibler');number=1
   case('itakura-saito');number=0
   case default;call require(.false.,'unknown NMF beta_loss text');number=0
   end select
  else
   number=value%as_real()
  end if
 end function
 real(dp)function nmf_alpha_h(value)result(number)
  type(parameter_value),intent(in)::value
  if(value%kind==4)then
   call require(value%as_text()=='same','NMF alpha_H text must be same');number=-1
  else
   number=value%as_real()
   call require(number>=0,'NMF alpha_H numeric value must be nonnegative')
  end if
 end function
 function ica_whiten(value)result(text)
  type(parameter_value),intent(in)::value
  character(:),allocatable::text
  if(value%kind==3)then
   call require(.not.value%as_logical(),'FastICA whiten=True is not supported by sklearn 1.6.1');text='none'
  else
   text=text_value(value,24)
   call require(text=='unit-variance'.or.text=='arbitrary-variance','invalid FastICA whiten text')
  end if
 end function
end module
