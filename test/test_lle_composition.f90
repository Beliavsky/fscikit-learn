program test_lle_composition
 use sklearn_common,only:dp,require
 use sklearn_locally_linear,only:locally_linear_embedding
 use sklearn_pipeline,only:pipeline
 use sklearn_feature_composition,only:feature_union,column_transformer
 use sklearn_feature_extraction,only:feature_string
 use sklearn_search_adapters,only:reset_search_clone,set_search_params
 use sklearn_parameter_space,only:parameter_set,param
 use sklearn_search,only:grid_search_cv
 use sklearn_linear_model,only:ridge
 implicit none
 type(locally_linear_embedding)::base,reference
 type(pipeline)::graph,prefix
 type(feature_union)::combined
 type(column_transformer)::columns
 type(ridge)::tail,direct
 type(grid_search_cv)::search
 type(parameter_set)::settings
 type(feature_string),allocatable::names(:)
 real(dp)::x(24,4),q(5,4),y(24)
 real(dp),allocatable::z(:,:),expected(:,:),prediction(:)
 integer::i,j,k
 character(20)::arg
 character(8),parameter::methods(4)=[character(8)::'standard','hessian','modified','ltsa']
 call get_command_argument(1,arg)
 do i=1,24
  do j=1,4
   x(i,j)=sin(.731_dp*i*j)+cos(.213_dp*i*i+.191_dp*j)+.02_dp*i*j
  end do
  y(i)=1+2*x(i,1)-x(i,2)
 end do
 q=x(:5,:)+.017_dp;base%n_neighbors=11;base%n_components=2;tail%alpha=.3_dp
 if(arg=='unfitted')then
  names=base%get_feature_names_out();error stop 'unfitted guard missed'
 end if
 if(arg=='names')then
  call base%fit(x);names=base%get_feature_names_out(['one','two']);error stop 'name count guard missed'
 end if
 allocate(settings%items(1))
 do k=1,4
  base%method=methods(k);reference=base;expected=reference%fit_transform(x)
  graph=pipeline();allocate(graph%steps(2));graph%steps(1)%name='map';graph%steps(2)%name='ridge'
  allocate(graph%steps(1)%model,source=base);allocate(graph%steps(2)%model,source=tail)
  call graph%fit(x,y);direct=tail;call direct%fit(expected,y);z=reference%transform(q)
  prediction=direct%predict(z)
  call require(maxval(abs(graph%predict(q)-prediction))<1.e-10_dp,'LLE Pipeline query regression')
  prefix=graph%slice(1,1);expected=prefix%transform(q);names=prefix%get_feature_names_out()
  call require(maxval(abs(expected-z))<1.e-10_dp,'LLE Pipeline transform')
  call require(size(names)==2.and.names(1)%text=='locallylinearembedding0','LLE names')
  call require(.not.prefix%can_inverse(),'LLE has no inverse')
  combined=feature_union();allocate(combined%transformer_list(2))
  combined%transformer_list(1)%name='map';allocate(combined%transformer_list(1)%model,source=reference)
  combined%transformer_list(2)%name='raw';combined%transformer_list(2)%action='passthrough'
  z=combined%fit_transform(x);names=combined%get_feature_names_out()
  call require(all(shape(z)==[24,6]).and.names(1)%text=='map__locallylinearembedding0','LLE FeatureUnion')
  columns=column_transformer();allocate(columns%transformers(1));columns%transformers(1)%name='map'
  columns%transformers(1)%columns=[4,2,1];allocate(columns%transformers(1)%model,source=reference)
  z=columns%fit_transform(x);expected=reference%fit_transform(x(:,[4,2,1]));names=columns%get_feature_names_out()
  call require(maxval(abs(z-expected))<1.e-10_dp.and.names(1)%text=='map__locallylinearembedding0','LLE selected columns')
  select type(m=>columns%transformers(1)%model)
  type is(locally_linear_embedding)
   call require(m%n_features_in_==4,'LLE ColumnTransformer preserves prototype')
  end select
  settings%items(1)%name='map__n_components';settings%items(1)%value=param(1)
  call set_search_params(columns,settings);z=columns%fit_transform(x)
  call require(size(z,2)==1,'LLE nested component control')
  search=grid_search_cv();allocate(search%estimator,source=graph)
  allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1));search%param_grid(1)%axes(1)%name='map__n_neighbors'
  search%param_grid(1)%axes(1)%values=[param(9),param(11)];search%cv=3;search%scoring='neg_mean_squared_error'
  call search%fit(x,y);call require(size(search%cv_results_%params)==2,'LLE grid candidates')
  call base%fit(x);call reset_search_clone(base)
  call require(.not.allocated(base%embedding_).and..not.allocated(base%x_fit_),'LLE clone clears coordinates/features')
  call require(.not.allocated(base%weights_).and..not.allocated(base%neighbors_),'LLE clone clears neighbor state')
  call require(base%method==methods(k).and.base%n_neighbors==11.and.base%n_features_in_==0,'LLE clone constructor/metadata')
 end do
 print *,'LLE compositions/search passed'
end program
