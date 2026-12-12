program test_isomap_composition
 use sklearn_common,only:dp,require
 use sklearn_manifold,only:isomap
 use sklearn_pipeline,only:pipeline
 use sklearn_feature_composition,only:feature_union,column_transformer,reset_composition_fit
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_feature_extraction,only:feature_string
 use sklearn_search_adapters,only:reset_search_clone,set_search_params,search_pairwise
 use sklearn_parameter_space,only:parameter_set,param
 use sklearn_search,only:grid_search_cv
 use sklearn_linear_model,only:ridge
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 implicit none
 type(isomap)::base,reference
 type(pipeline)::graph,prefix
 type(feature_union)::combined
 type(column_transformer)::columns
 type(ridge)::tail,direct
 type(grid_search_cv)::search
 type(parameter_set)::settings
 type(feature_string),allocatable::names(:)
 type(csr_matrix)::sparse
 type(composition_matrix)::mapped
 real(dp)::x(25,3),y(25),d(25,25)
 real(dp),allocatable::z(:,:),expected(:,:),prediction(:)
 integer::i,j
 logical::handled
 do i=1,25
  x(i,:)=[.13_dp*i,sin(.31_dp*i),cos(.17_dp*i)]
  y(i)=1+2*x(i,1)-x(i,2)
 end do
 base%n_neighbors=4;base%n_components=2;base%eigen_solver='dense';base%path_method='D'
 reference=base;expected=reference%fit_transform(x)
 tail%alpha=.3_dp
 allocate(graph%steps(2));graph%steps(1)%name='map';graph%steps(2)%name='ridge'
 allocate(graph%steps(1)%model,source=base);allocate(graph%steps(2)%model,source=tail)
 call graph%fit(x,y);direct=tail;call direct%fit(expected,y)
 prediction=direct%predict(expected)
 call require(maxval(abs(graph%predict(x)-prediction))<1.e-10_dp,'Isomap Pipeline prediction')
 prefix=graph%slice(1,1);z=prefix%transform(x);names=prefix%get_feature_names_out()
 call require(maxval(abs(z-reference%transform(x)))<1.e-10_dp,'Isomap Pipeline transform')
 call require(size(names)==2.and.names(1)%text=='isomap0','Isomap Pipeline names')
 call require(.not.prefix%can_inverse(),'Isomap has no inverse')
 call base%fit(x);call reset_search_clone(base)
 call require(.not.allocated(base%embedding_).and..not.allocated(base%dist_matrix_),'Isomap clone clears learned arrays')
 call require(base%n_features_in_==0.and.base%path_method=='D'.and.base%eigen_solver=='dense','Isomap clone retains constructors')
 call require(.not.allocated(base%kernel_pca_%eigenvalues_),'Isomap clone clears inner eigensystem')
 allocate(combined%transformer_list(2));combined%transformer_list(1)%name='map'
 allocate(combined%transformer_list(1)%model,source=reference)
 combined%transformer_list(2)%name='raw';combined%transformer_list(2)%action='passthrough'
 z=combined%fit_transform(x);names=combined%get_feature_names_out()
 call require(all(shape(z)==[25,5]).and.names(1)%text=='map__isomap0','Isomap FeatureUnion names/width')
 call require(maxval(abs(z(:,1:2)-expected))<1.e-10_dp,'Isomap FeatureUnion coordinates')
 allocate(columns%transformers(1));columns%transformers(1)%name='map';columns%transformers(1)%columns=[3,1]
 allocate(columns%transformers(1)%model,source=reference)
 z=columns%fit_transform(x);expected=reference%fit_transform(x(:,[3,1]));names=columns%get_feature_names_out()
 call require(maxval(abs(z-expected))<1.e-10_dp.and.names(1)%text=='map__isomap0','Isomap ColumnTransformer selection')
 call require(reference%n_features_in_==2,'reference refitted')
 select type(m=>columns%transformers(1)%model)
 type is(isomap)
  call require(m%n_features_in_==3,'ColumnTransformer preserves caller prototype')
 end select
 allocate(settings%items(1));settings%items(1)%name='map__n_components';settings%items(1)%value=param(1)
 call set_search_params(columns,settings);z=columns%fit_transform(x)
 call require(size(z,2)==1,'Isomap nested ColumnTransformer parameter')
 allocate(search%estimator,source=graph);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
 search%param_grid(1)%axes(1)%name='map__n_neighbors';search%param_grid(1)%axes(1)%values=[param(3),param(5)]
 search%cv=3;search%scoring='neg_mean_squared_error';call search%fit(x,y)
 call require(size(search%cv_results_%params)==2,'Isomap grid candidates')
 call require(all(abs(search%predict(x)-y)<2),'Isomap grid refit prediction')
 settings%items(1)%name='n_neighbors';settings%items(1)%value=param();call set_search_params(base,settings)
 settings%items(1)%name='radius';settings%items(1)%value=param(10._dp);call set_search_params(base,settings)
 settings%items(1)%name='max_iter';settings%items(1)%value=param();call set_search_params(base,settings)
 call require(base%n_neighbors==0.and.base%radius==10.and.base%max_iter==0,'Isomap optional constructor parameters')
 call reset_composition_fit(base,handled);call require(handled.and.base%radius==10,'composition clone radius retained')
 do i=1,25
  do j=1,25
   d(i,j)=sqrt(sum((x(i,:)-x(j,:))**2))
  end do
 end do
 base%metric='precomputed';base%n_neighbors=4;base%radius=-1
 call require(.not.search_pairwise(base),'Source Isomap precomputed pairwise tag remains false')
 graph=pipeline();allocate(graph%steps(1));graph%steps(1)%name='map';allocate(graph%steps(1)%model,source=base)
 sparse=csr_from_dense(d);call graph%fit(sparse);mapped=graph%transform_mixed(sparse);z=mapped%dense;expected=base%fit_transform(sparse);expected=base%transform(sparse)
 call require(maxval(abs(z-expected))<1.e-10_dp,'Isomap CSR precomputed Pipeline')
 print *,'Isomap compositions and search passed'
end program
