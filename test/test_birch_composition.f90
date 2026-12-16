program test_birch_composition
 use sklearn_common,only:dp,require
 use sklearn_cluster,only:birch
 use sklearn_pipeline,only:pipeline
 use sklearn_feature_composition,only:feature_union,column_transformer,clone_model,unsupervised_score_supported
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_feature_extraction,only:feature_string
 use sklearn_sparse,only:csr_from_dense,csr_matrix,csr_from_arrays
 use sklearn_parameter_space,only:parameter_set,param
 use sklearn_search_adapters,only:set_search_params,reset_search_clone
 use sklearn_search,only:grid_search_cv
 implicit none
 type(birch)::base
 type(pipeline)::model
 type(feature_union)::joined
 type(column_transformer)::columns
 type(composition_matrix)::z
 type(csr_matrix)::sparse
 type(parameter_set)::settings
 type(grid_search_cv)::search
 type(feature_string),allocatable::names(:)
 class(*),allocatable::copy
 real(dp)::x(12,4)
 real(dp),allocatable::expected(:,:),mapped(:,:)
 integer,allocatable::labels(:)
 integer::i
 character(32)::guard
 do i=1,12;x(i,:)=[real((i-1)/4,dp)*3,real(mod(i,4),dp)/100,0._dp,1._dp];end do
 call get_command_argument(1,guard)
 base%threshold=.1_dp;base%branching_factor=2;base%n_clusters=0
 if(guard=='names_unfitted')then;names=base%get_feature_names_out();error stop 'names guard';end if
 if(guard=='memory')then
  call memory_case();stop
 end if
 allocate(settings%items(1));settings%items(1)%name='n_clusters';settings%items(1)%value=param()
 if(guard=='zero')settings%items(1)%value=param(0)
 call set_search_params(base,settings)
 if(guard=='zero')error stop 'zero guard'
 allocate(model%steps(1));model%steps(1)%name='birch';allocate(model%steps(1)%model,source=base)
 sparse=csr_from_dense(x);z=model%fit_transform_mixed(sparse);call base%fit(x);expected=base%transform(x)
 call require(allocated(z%dense).and.maxval(abs(z%dense-expected))<1.e-11_dp,'CSR Pipeline Birch distances')
 labels=model%fit_predict(sparse);call require(all(labels==base%predict(x)),'CSR Pipeline Birch fit_predict')
 call require(all(model%predict(sparse)==real(labels,dp)),'CSR Pipeline Birch out-of-sample labels')
 names=model%get_feature_names_out();call require(names(1)%text=='birch0'.and.size(names)==size(expected,2),'Birch output names')
 call require(.not.unsupervised_score_supported(base),'Birch does not invent a default score')
 if(guard=='name_count')then;names=base%get_feature_names_out(['one']);error stop 'name length guard';end if
 if(guard=='fit_predict_false')then
  call base%bridge_reset();base%compute_labels=.false.
  block
   type(pipeline)::fresh
   allocate(fresh%steps(1));fresh%steps(1)%name='birch';allocate(fresh%steps(1)%model,source=base)
   labels=fresh%fit_predict(sparse)
  end block
  error stop 'compute labels guard'
 end if
 if(guard=='weights')then
  call model%fit(x,sample_weight=[(1._dp,i=1,12)]);error stop 'weight guard'
 end if
 call clone_model(model,copy)
 select type(copy)
 type is(pipeline)
  call require(.not.copy%is_fitted(),'pipeline clone clears fitting')
  select type(m=>copy%steps(1)%model)
  type is(birch)
   call require(.not.m%is_fitted().and.m%n_samples_seen_==0.and..not.allocated(m%labels_),'Birch clone clears CF state')
   call m%partial_fit(x(:3,:));call require(m%n_samples_seen_==3,'cloned Birch starts a new CF tree')
  end select
 end select
 allocate(joined%transformer_list(1));joined%transformer_list(1)%name='birch';joined%transformer_list(1)%weight=.7_dp
 allocate(joined%transformer_list(1)%model,source=base);z=joined%fit_transform_mixed(sparse)
 call require(maxval(abs(z%dense-.7_dp*expected))<1.e-11_dp,'CSR Birch feature union')
 allocate(columns%transformers(1));columns%transformers(1)%name='birch';columns%transformers(1)%columns=[1,2,3,4]
 allocate(columns%transformers(1)%model,source=base);z=columns%fit_transform_mixed(sparse)
 call require(maxval(abs(z%dense-expected))<1.e-11_dp,'CSR Birch column transformer')
 base%compute_labels=.false.
 block
  type(composition_matrix)::input
  input%sparse=sparse;call base%fit_storage(input)
 end block
 call require(base%is_fitted(),'compute_labels false still fits');labels=base%predict(x)
 allocate(search%estimator,source=base);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
 search%param_grid(1)%axes(1)%name='threshold';search%param_grid(1)%axes(1)%values=[param(.01_dp),param(.2_dp)]
 search%scorer_func=>score;search%cv=3
 if(guard=='default_score')nullify(search%scorer_func)
 call search%fit(x)
 if(guard=='default_score')error stop 'score guard'
 mapped=search%transform(x);labels=search%predict_class(x)
 call require(size(mapped,1)==12.and.size(labels)==12,'Birch search prediction and transform')
 print *,'BIRCH dense/CSR composition, names, clones, parameters and search PASS'
contains
 real(dp)function score(model,a,yr,yi)result(v)
  class(*),intent(in)::model
  real(dp),intent(in)::a(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  v=-100
  select type(model);type is(birch);v=-real(size(model%subcluster_centers_,1),dp);end select
 end function
 subroutine memory_case()
  type(pipeline)::p
  type(birch)::b
  type(csr_matrix)::a
  type(composition_matrix)::output
  integer,allocatable::v(:)
  integer::j,n,features
  n=400;features=100000;b%threshold=10;b%n_clusters=0;b%compute_labels=.false.
  a=csr_from_arrays(n,features,[(j,j=1,n+1)],[(1,j=1,n)],[(real(mod(j,7),dp)/100,j=1,n)])
  allocate(p%steps(1));p%steps(1)%name='birch';allocate(p%steps(1)%model,source=b)
  output=p%fit_transform_mixed(a);v=p%predict_class(a)
  call require(all(shape(output%dense)==[n,1]).and.all(v==0),'large CSR Birch graph avoids dense design')
  print *,'BIRCH CSR graph memory PASS'
 end subroutine
end program
