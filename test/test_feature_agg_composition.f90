program test_feature_agg_composition
 use sklearn_common,only:dp,require
 use sklearn_cluster,only:feature_agglomeration
 use sklearn_pipeline,only:pipeline
 use sklearn_feature_composition,only:column_transformer,clone_model,supported
 use sklearn_feature_extraction,only:feature_string
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_sparse,only:csr_from_dense
 use sklearn_parameter_space,only:parameter_set,param
 use sklearn_search_adapters,only:set_search_params
 use sklearn_search,only:grid_search_cv
 implicit none
 type(feature_agglomeration)::agg
 type(pipeline)::pipe
 type(column_transformer)::cols
 type(parameter_set)::settings
 type(grid_search_cv)::search
 type(feature_string),allocatable::names(:)
 type(composition_matrix)::mixed
 class(*),allocatable::cloned
 real(dp)::x(12,4)
 real(dp),allocatable::z(:,:),back(:,:)
 integer::i
 character(32)::guard
 do i=1,12;x(i,:)=[real(i,dp),real(i,dp)+.01_dp,real(i*i,dp),real(i*i,dp)+.1_dp];end do
 call get_command_argument(1,guard)
 if(guard=='unfitted_names')then;names=agg%get_feature_names_out();error stop 'names guard';end if
 call agg%fit(x)
 if(guard=='name_count')then;names=agg%get_feature_names_out(['a']);error stop 'name count guard';end if
 allocate(settings%items(1));settings%items(1)%name='pooling_func';settings%items(1)%value=param(pool)
 if(guard=='pool_string')settings%items(1)%value=param('mean')
 call set_search_params(agg,settings)
 if(guard=='pool_string')error stop 'pool parameter guard'
 call require(supported(agg).and.associated(agg%pooling_function),'FeatureAgg transformer and typed pooling')
 allocate(pipe%steps(1));pipe%steps(1)%name='agg';allocate(pipe%steps(1)%model,source=agg)
 z=pipe%fit_transform(x);back=pipe%inverse_transform(z);names=pipe%get_feature_names_out()
 call require(size(names)==2.and.names(1)%text=='featureagglomeration0','Source output names')
 call require(all(shape(back)==shape(x)).and.pipe%can_inverse(),'pipeline feature inverse')
 call clone_model(pipe,cloned)
 select type(cloned)
 type is(pipeline)
  call require(.not.cloned%is_fitted(),'pipeline constructor clone')
  select type(m=>cloned%steps(1)%model)
  type is(feature_agglomeration)
   call require(.not.allocated(m%labels_).and.associated(m%pooling_function),'nested feature callback clone')
  end select
 end select
 allocate(cols%transformers(1));cols%transformers(1)%name='agg';cols%transformers(1)%columns=[1,2,3,4]
 allocate(cols%transformers(1)%model,source=agg)
 if(guard=='sparse_fit')then;mixed=cols%fit_transform_mixed(csr_from_dense(x));error stop 'sparse guard';end if
 allocate(search%estimator,source=agg);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
 search%param_grid(1)%axes(1)%name='n_clusters';search%param_grid(1)%axes(1)%values=[param(2),param(3)]
 search%cv=3;search%scorer_func=>score
 if(guard=='no_refit')search%refit=.false.
 call search%fit(x);z=search%transform(x)
 if(guard=='no_refit')error stop 'no-refit guard'
 back=search%inverse_transform(z)
 call require(size(z,2)==2.and.all(shape(back)==shape(x)),'search delegates transform and inverse')
 print *,'FeatureAgglomeration transformer integration PASS'
contains
 function pool(a)result(v)
  real(dp),intent(in)::a(:,:)
  real(dp),allocatable::v(:)
  v=maxval(a,dim=2)-minval(a,dim=2)
 end function
 function score(model,a,yr,yi)result(v)
  class(*),intent(in)::model
  real(dp),intent(in)::a(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  real(dp)::v
  v=-100
  select type(model);type is(feature_agglomeration);v=-real(model%n_clusters_,dp);end select
 end function
end program
