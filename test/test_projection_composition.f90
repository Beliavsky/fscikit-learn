program test_projection_composition
 use sklearn_common,only:dp,require
 use sklearn_random_projection,only:gaussian_random_projection,sparse_random_projection
 use sklearn_pipeline,only:pipeline
 use sklearn_feature_composition,only:feature_union,column_transformer
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_feature_extraction,only:feature_string
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_linear_model,only:ridge
 use sklearn_search_adapters,only:reset_search_clone,set_search_params
 use sklearn_parameter_space,only:parameter_set,param
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
 implicit none
 type(gaussian_random_projection)::g
 type(sparse_random_projection)::s
 type(pipeline)::graph,prefix
 type(feature_union)::combined
 type(column_transformer)::columns
 type(ridge)::tail,direct
 type(composition_matrix)::mapped,back
 type(csr_matrix)::sparse
 type(parameter_set)::settings
 type(feature_string),allocatable::names(:)
 character(:),allocatable::text(:)
 real(dp)::x(20,6),y(20),weights(20)
 real(dp),allocatable::z(:,:),expected(:,:),prediction(:),actual(:)
 integer::i,j
 character(24)::arg
 call get_command_argument(1,arg)
 do i=1,20
  do j=1,6
   x(i,j)=sin(.17_dp*i*j)+cos(.31_dp*(i+j))
  end do
  y(i)=x(i,1)-2*x(i,2)+.3_dp*x(i,6)
 end do
 g%n_components=3;g%random_state=42;s%n_components=3;s%random_state=42;s%density=.3_dp
 if(arg=='density_nan')then
  allocate(settings%items(1));settings%items(1)%name='density';settings%items(1)%value=param(ieee_value(0._dp,ieee_quiet_nan))
  call set_search_params(s,settings);error stop 'NaN density accepted'
 end if
 if(arg=='names_unfitted')then
  text=g%get_feature_names_out();error stop 'unfitted names accepted'
 end if
 call g%fit(x)
 if(arg=='names_width')then
  text=g%get_feature_names_out(['wrong']);error stop 'wrong name count accepted'
 end if
 text=g%get_feature_names_out();call require(size(text)==3.and.text(1)=='gaussianrandomprojection0','Gaussian names')
 sparse=csr_from_dense(x);mapped=s%fit_transform_mixed(sparse)
 call require(allocated(mapped%sparse),'Source sparse output selection')
 text=s%get_feature_names_out();call require(text(1)=='sparserandomprojection0','Sparse names')
 s%dense_output=.true.;mapped=s%transform_mixed(sparse);call require(allocated(mapped%dense),'dense_output control')
 s%dense_output=.false.;s%density=1;call s%fit(sparse);mapped=s%transform_mixed(sparse)
 call require(allocated(mapped%dense),'density-one dense components imply dense output')
 s%density=.3_dp;s%store_sparse_components=.true.
 allocate(graph%steps(2));graph%steps(1)%name='project';graph%steps(2)%name='ridge'
 allocate(graph%steps(1)%model,source=s);allocate(graph%steps(2)%model,source=tail)
 tail%solver='lsqr';tail%tol=1.e-12_dp;tail%alpha=.5_dp
 select type(t=>graph%steps(2)%model)
 type is(ridge);t=tail
 end select
 call graph%fit(sparse,y);prefix=graph%slice(1,1);mapped=prefix%transform_mixed(sparse)
 call require(allocated(mapped%sparse),'CSR Pipeline prefix output')
 actual=graph%predict(sparse);z=s%fit_transform(x);direct=tail;call direct%fit(z,y);prediction=direct%predict(z)
 call require(maxval(abs(actual-prediction))<1.e-9_dp,'projection Pipeline delegates to Ridge')
 names=prefix%get_feature_names_out();call require(names(1)%text=='sparserandomprojection0','Pipeline projection names')
 back=prefix%inverse_storage(mapped);expected=s%inverse_transform(z)
 call require(maxval(abs(back%dense-expected))<1.e-12_dp,'CSR inverse bridge')
 if(arg=='weights')then
  weights=1;z=prefix%fit_transform(x,sample_weight=weights);error stop 'projection weights accepted'
 end if
 call reset_search_clone(prefix)
 select type(t=>prefix%steps(1)%model)
 type is(sparse_random_projection)
  call require(.not.t%is_fitted().and..not.allocated(t%inverse_components_),'clone removes fitted projection state')
  call require(t%density==.3_dp.and.t%store_sparse_components,'clone retains constructor/storage controls')
 end select
 allocate(settings%items(2));settings%items(1)%name='project__dense_output';settings%items(1)%value=param(.true.)
 settings%items(2)%name='project__density';settings%items(2)%value=param('auto');call set_search_params(prefix,settings)
 mapped=prefix%fit_transform_mixed(sparse);call require(allocated(mapped%dense),'nested typed parameter routing')
 allocate(combined%transformer_list(2));combined%transformer_list(1)%name='g';combined%transformer_list(2)%name='s'
 allocate(combined%transformer_list(1)%model,source=g);allocate(combined%transformer_list(2)%model,source=s)
 mapped=combined%fit_transform_mixed(sparse);names=combined%get_feature_names_out()
 call require(mapped%n_cols()==6.and.allocated(mapped%sparse),'projection FeatureUnion sparse stacking')
 call require(names(4)%text=='s__sparserandomprojection0','FeatureUnion projection names')
 allocate(columns%transformers(1));columns%transformers(1)%name='g';columns%transformers(1)%columns=[1,3,6]
 allocate(columns%transformers(1)%model,source=g);mapped=columns%fit_transform_mixed(sparse);names=columns%get_feature_names_out()
 call require(mapped%n_cols()==3.and.names(1)%text=='g__gaussianrandomprojection0','projection ColumnTransformer')
 print *,'random projection dense/CSR compositions and names passed'
end program
