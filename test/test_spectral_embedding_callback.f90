program test_spectral_embedding_callback
 use sklearn_common,only:dp,require
 use sklearn_spectral,only:spectral_embedding
 use sklearn_sparse,only:csr_from_dense,csr_from_arrays,csr_matrix
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_kernel_dispatch,only:pairwise_kernels
 use sklearn_pipeline,only:pipeline
 use sklearn_feature_composition,only:clone_model,feature_union
 use sklearn_parameter_space,only:parameter_set,param
 use sklearn_search_adapters,only:set_search_params,search_pairwise
 use sklearn_search,only:grid_search_cv,affinity_param
 implicit none
 type(spectral_embedding)::model,reference
 type(pipeline)::pipe
 type(feature_union)::union
 type(grid_search_cv)::search
 type(parameter_set)::settings
 type(composition_matrix)::mapped
 type(csr_matrix)::wide
 class(*),allocatable::copy
 real(dp)::x(18,3)
 real(dp),allocatable::z(:,:),expected(:,:)
 integer::i,calls
 character(32)::guard
 call get_command_argument(1,guard);calls=0
 model%random_state=42;model%eigen_solver='arpack';model%n_components=2
 model%affinity='precomputed';model%affinity_function=>graph
 if(guard=='seed')then
  model%random_state=-1;call model%fit(reshape([1._dp,2._dp],[2,1]));error stop 'negative seed guard'
 end if
 if(guard=='memory')then
  wide=csr_from_arrays(64,200000,[(i,i=1,65)],[(i,i=1,64)],[(1._dp,i=1,64)])
  model%affinity_function=>chain;z=model%fit_transform(wide)
  call require(all(shape(z)==[64,2]),'callback CSR memory dimensions')
  print *,'whole-matrix callback without dense feature table';stop
 end if
 do i=1,18;x(i,:)=[sin(.31_dp*i)+.1_dp*i,cos(.17_dp*i),sin(.53_dp*i)];end do
 call require(.not.search_pairwise(model),'matrix callable overrides stale precomputed tag')
 z=model%fit_transform(x);call require(calls==1,'whole-input affinity callback runs once per fit')
 reference=model;nullify(reference%affinity_function);reference%affinity='rbf';reference%gamma=.4_dp
 expected=reference%fit_transform(x)
 call require(maxval(abs(matmul(z,transpose(z))-matmul(expected,transpose(expected))))<1.e-9_dp,'callback and RBF embeddings')
 call clone_model(model,copy)
 select type(copy)
 type is(spectral_embedding)
  call require(associated(copy%affinity_function,graph).and..not.allocated(copy%embedding_).and..not.allocated(copy%affinity_matrix_),'matrix callback constructor clone')
 end select
 allocate(settings%items(1));settings%items(1)%name='affinity';settings%items(1)%value=param('precomputed')
 call set_search_params(model,settings);call require(.not.associated(model%affinity_function).and.search_pairwise(model),'string clears matrix callback')
 settings%items(1)%value=affinity_param(graph);call set_search_params(model,settings)
 call require(associated(model%affinity_function,graph).and..not.search_pairwise(model),'typed whole-matrix callback')
 if(guard=='empty'.or.guard=='square')then
  model%affinity_function=>bad_graph;call model%fit(x);error stop 'invalid callback graph accepted'
 end if
 if(guard=='sparse_bound')then
  model%affinity_function=>small_sparse;model%n_components=4;call model%fit(x);error stop 'sparse ARPACK boundary accepted'
 end if
 allocate(pipe%steps(1));pipe%steps(1)%name='embedding';allocate(pipe%steps(1)%model,source=model)
 if(guard=='weights')then;z=pipe%fit_transform(x,sample_weight=[(1._dp,i=1,18)]);error stop 'weights guard';end if
 mapped=pipe%fit_transform_mixed(csr_from_dense(x));z=mapped%to_dense()
 call require(maxval(abs(matmul(z,transpose(z))-matmul(expected,transpose(expected))))<1.e-9_dp,'CSR whole-input callback')
 if(guard=='transform')then;z=pipe%transform(x);error stop 'transform guard';end if
 if(guard=='union')then
  allocate(union%transformer_list(1));union%transformer_list(1)%name='embedding';allocate(union%transformer_list(1)%model,source=model)
  z=union%fit_transform(x);error stop 'union guard'
 end if
 model%affinity_function=>small_sparse;z=model%fit_transform(x)
 call require(all(shape(z)==[5,2]).and.model%n_features_in_==3,'Source callback graph may have a different sample count')
 allocate(search%estimator,source=pipe);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
 search%param_grid(1)%axes(1)%name='embedding__affinity';search%param_grid(1)%axes(1)%values=[affinity_param(graph),affinity_param(chain)]
 search%cv=3;search%scorer_func=>score;call search%fit(x)
 call require(size(search%cv_results_%params)==2,'whole-input callback search')
 print *,'SpectralEmbedding whole-input dense/CSR callbacks, shapes, clones and searches PASS'
contains
 function graph(input)result(output)
  type(composition_matrix),intent(in)::input
  type(composition_matrix)::output
  if(guard=='seed')error stop 'callback invoked before seed validation'
  calls=calls+1
  if(allocated(input%dense))then;output%dense=pairwise_kernels(input%dense,metric='rbf',gamma=.4_dp)
  else;output%dense=pairwise_kernels(input%sparse,metric='rbf',gamma=.4_dp);end if
 end function
 function chain(input)result(output)
  type(composition_matrix),intent(in)::input
  type(composition_matrix)::output
  real(dp),allocatable::a(:,:)
  integer::j
  allocate(a(input%n_rows(),input%n_rows()));a=0
  do j=1,size(a,1);a(j,j)=1;if(j<size(a,1))then;a(j,j+1)=.8_dp;a(j+1,j)=.8_dp;end if;end do
  output%sparse=csr_from_dense(a)
 end function
 function small_sparse(input)result(output)
  type(composition_matrix),intent(in)::input
  type(composition_matrix)::output
  real(dp)::a(5,5)
  integer::j,k
  do j=1,5;do k=1,5;a(j,k)=exp(-.2_dp*real((j-k)**2,dp));end do;end do
  output%sparse=csr_from_dense(a)
 end function
 function bad_graph(input)result(output)
  type(composition_matrix),intent(in)::input
  type(composition_matrix)::output
  if(guard=='empty')then;allocate(output%dense(0,0));else;allocate(output%dense(5,4));output%dense=1;end if
 end function
 recursive real(dp)function objective(m)result(v)
  class(*),intent(in)::m
  v=0
  select type(m)
  type is(spectral_embedding);v=-real(size(m%embedding_,2),dp)
  type is(pipeline);v=objective(m%steps(size(m%steps))%model)
  end select
 end function
 real(dp)function score(model,a,yr,yi)result(v)
  class(*),intent(in)::model
  real(dp),intent(in)::a(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  v=objective(model)
 end function
end program
