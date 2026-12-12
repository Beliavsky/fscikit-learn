program reference_lle_composition_driver
 use sklearn_common,only:dp
 use sklearn_locally_linear,only:locally_linear_embedding
 use sklearn_pipeline,only:pipeline
 use sklearn_feature_composition,only:feature_union,column_transformer
 use sklearn_linear_model,only:ridge
 use sklearn_search,only:grid_search_cv
 use sklearn_parameter_space,only:param
 implicit none
 type(locally_linear_embedding)::base
 type(pipeline)::graph,prefix
 type(feature_union)::combined
 type(column_transformer)::columns
 type(ridge)::tail
 type(grid_search_cv)::search
 real(dp)::x(24,4),q(5,4),y(24)
 real(dp),allocatable::z(:,:),training(:,:)
 character(20)::arg
 character(8),parameter::methods(4)=[character(8)::'standard','hessian','modified','ltsa']
 integer::i,j,k
 call get_command_argument(1,arg);read(arg,*)k
 do i=1,24
  do j=1,4
   x(i,j)=sin(.731_dp*i*j)+cos(.213_dp*i*i+.191_dp*j)+.02_dp*i*j
  end do
  y(i)=1+2*x(i,1)-x(i,2)
 end do
 q=x(:5,:)+.017_dp;base%n_neighbors=11;base%n_components=2;base%method=methods(1+mod(k-1,4))
 if(k>4)base%reg=.05_dp
 tail%alpha=.3_dp
 allocate(graph%steps(2));graph%steps(1)%name='map';graph%steps(2)%name='ridge'
 allocate(graph%steps(1)%model,source=base);allocate(graph%steps(2)%model,source=tail)
 call graph%fit(x,y);prefix=graph%slice(1,1);z=prefix%transform(q);training=prefix%transform(x)
 write(*,'(*(es25.16e3,1x))')matmul(training,transpose(training)),matmul(z,transpose(training)),matmul(z,transpose(z))
 write(*,'(*(es25.16e3,1x))')graph%predict(q)
 allocate(combined%transformer_list(2));combined%transformer_list(1)%name='map'
 allocate(combined%transformer_list(1)%model,source=base);combined%transformer_list(2)%name='raw'
 combined%transformer_list(2)%action='passthrough';z=combined%fit_transform(x);z=combined%transform(q)
 write(*,'(*(es25.16e3,1x))')matmul(z,transpose(z))
 allocate(columns%transformers(1));columns%transformers(1)%name='map';columns%transformers(1)%columns=[4,2,1]
 allocate(columns%transformers(1)%model,source=base);z=columns%fit_transform(x);z=columns%transform(q)
 write(*,'(*(es25.16e3,1x))')matmul(z,transpose(z))
 allocate(search%estimator,source=graph);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
 search%param_grid(1)%axes(1)%name='map__n_neighbors';search%param_grid(1)%axes(1)%values=[param(9),param(11)]
 search%cv=3;search%scoring='neg_mean_squared_error';call search%fit(x,y)
 write(*,'(*(es25.16e3,1x))')search%cv_results_%mean_test_score,search%predict(q)
end program
