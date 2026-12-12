program reference_isomap_composition_driver
 use sklearn_common,only:dp
 use sklearn_manifold,only:isomap
 use sklearn_pipeline,only:pipeline
 use sklearn_feature_composition,only:feature_union,column_transformer
 use sklearn_linear_model,only:ridge
 use sklearn_search,only:grid_search_cv
 use sklearn_parameter_space,only:param
 implicit none
 type(isomap)::base
 type(pipeline)::graph,prefix
 type(feature_union)::combined
 type(column_transformer)::columns
 type(grid_search_cv)::search
 type(ridge)::tail
 real(dp)::x(25,3),y(25),q(8,3)
 real(dp),allocatable::z(:,:)
 integer::i,k
 character(20)::arg
 call get_command_argument(1,arg);read(arg,*)k
 do i=1,25
  x(i,:)=[.13_dp*i,sin(.31_dp*i),cos(.17_dp*i)];y(i)=1+2*x(i,1)-x(i,2)
 end do
 q=x(2:9,:)+.01_dp
 base%n_neighbors=3+2*mod(k,2);base%n_components=1+mod(k/2,2);base%eigen_solver='dense'
 if(k<=4)then
  base%metric='minkowski';base%p=1
 else
  base%metric='euclidean'
 end if
 if(mod(k,2)==0)then
  base%path_method='FW'
 else
  base%path_method='D'
 end if
 tail%alpha=.3_dp
 allocate(graph%steps(2));graph%steps(1)%name='map';graph%steps(2)%name='ridge'
 allocate(graph%steps(1)%model,source=base);allocate(graph%steps(2)%model,source=tail)
 call graph%fit(x,y);prefix=graph%slice(1,1);z=prefix%transform(q)
 write(*,'(*(es25.16e3,1x))')z
 write(*,'(*(es25.16e3,1x))')graph%predict(q)
 allocate(combined%transformer_list(2));combined%transformer_list(1)%name='map'
 allocate(combined%transformer_list(1)%model,source=base)
 combined%transformer_list(2)%name='raw';combined%transformer_list(2)%action='passthrough'
 z=combined%fit_transform(x);z=combined%transform(q);write(*,'(*(es25.16e3,1x))')z
 allocate(columns%transformers(1));columns%transformers(1)%name='map';columns%transformers(1)%columns=[3,1]
 allocate(columns%transformers(1)%model,source=base);z=columns%fit_transform(x)
 z=columns%transform(q);write(*,'(*(es25.16e3,1x))')z
 allocate(search%estimator,source=graph);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
 search%param_grid(1)%axes(1)%name='map__n_neighbors';search%param_grid(1)%axes(1)%values=[param(3),param(5)]
 search%cv=3;search%scoring='neg_mean_squared_error';call search%fit(x,y)
 write(*,'(*(es25.16e3,1x))')search%cv_results_%mean_test_score
 write(*,'(*(es25.16e3,1x))')search%predict(q)
end program
