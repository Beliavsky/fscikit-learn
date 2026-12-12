program reference_frozen_iterative_driver
 use sklearn_common,only:dp
 use sklearn_iterative_impute,only:iterative_imputer,clone_iterative_parameters
 use sklearn_frozen,only:frozen_estimator
 use sklearn_pipeline,only:pipeline
 use sklearn_feature_composition,only:feature_union,column_transformer
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_feature_extraction,only:feature_string
 use sklearn_linear_model,only:ridge
 use sklearn_search,only:grid_search_cv
 use sklearn_parameter_space,only:param
 implicit none
 type(iterative_imputer),target::imputer
 type(iterative_imputer)::fresh
 type(frozen_estimator),target::frozen,nested
 class(frozen_estimator),pointer::alias
 type(pipeline),target::inner
 type(pipeline)::graph
 type(feature_union),target::combined
 type(column_transformer),target::columns
 type(composition_matrix)::mapped
 type(ridge)::r
 type(grid_search_cv)::search
 type(feature_string),allocatable::names(:)
 real(dp)::x(24,4),xf(24,4),q(9,4),y(24),score
 real(dp),allocatable::z(:,:),a(:,:),b(:,:),c(:,:),v(:)
 integer::kind,seed,posterior,variant,i,j,unit
 character(220)::input_names(4)
 character(1024)::path
 call get_command_argument(1,path);open(newunit=unit,file=trim(path),status='old')
 read(unit,*)kind,seed,posterior,variant;close(unit)
 do i=1,24
  do j=1,4
   x(i,j)=sin(.17_dp*i*j)+.03_dp*j
  end do
  y(i)=x(i,1)-.7_dp*x(i,2)+x(i,3)
  if(mod(i,3)==0)x(i,1)=-99
  if(mod(i,4)==0)x(i,3)=-99
 end do
 if(variant==2)x(:,4)=-99
 xf=x;where(xf/=-99)xf=xf+.15_dp
 q=x(:9,:)
 imputer%missing_is_nan=.false.;imputer%missing_values=-99;imputer%max_iter=2;imputer%tol=0
 imputer%random_state=seed;imputer%sample_posterior=posterior==1
 if(variant==1)then
  imputer%max_iter=0;imputer%add_indicator=.true.
 else if(variant==2)then
  imputer%initial_strategy='constant';imputer%fill_value=.25_dp;imputer%add_indicator=.true.
 end if
 if(variant==3)then
  do i=1,4
   input_names(i)=repeat(achar(iachar('a')+i-1),220)
  end do
  call imputer%fit(x,input_names)
 else
  call imputer%fit(x)
 end if
 frozen%estimator=>imputer
 call frozen%fit('ignored',-1,sample_weight=-99)
 a=frozen%transform_mutable(q);alias=>frozen%clone();b=alias%transform_mutable(q);c=imputer%transform(q)
 write(*,'(*(es25.16e3,1x))')a,b,c
 fresh=clone_iterative_parameters(imputer)
 r%alpha=.5_dp;r%solver='lsqr';r%tol=1.e-12_dp
 select case(kind)
 case(1,2)
  if(kind==1)then
   z=frozen%transform_mutable(xf);a=frozen%transform_mutable(q);b=frozen%transform_mutable(q)
   names=frozen%get_feature_names_out()
  else
   nested%estimator=>frozen;call nested%fit()
   z=nested%transform_mutable(xf);a=nested%transform_mutable(q);b=nested%transform_mutable(q)
   names=nested%get_feature_names_out()
  end if
 case(3,9)
  allocate(graph%steps(2));graph%steps(1)%name='fixed';graph%steps(2)%name='ridge'
  allocate(graph%steps(1)%model,source=frozen);allocate(graph%steps(2)%model,source=r)
  if(kind==3)then
   call graph%fit(xf,y)
   v=graph%predict_mutable(q);a=reshape(v,[size(v),1]);score=graph%score_mutable(q,y(:9))
   v=graph%predict_mutable(q);b=reshape(v,[size(v),1])
  else
   allocate(search%estimator,source=graph);search%cv=3;search%return_train_score=.true.
   search%scoring='neg_mean_squared_error'
   allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
   search%param_grid(1)%axes(1)%name='ridge__alpha';search%param_grid(1)%axes(1)%values=[param(.5_dp),param(1.5_dp)]
   call search%fit(xf,y)
   write(*,'(*(es25.16e3,1x))')search%cv_results_%split_test_score,search%cv_results_%mean_test_score,search%cv_results_%std_test_score,real(search%cv_results_%rank_test_score,dp),search%cv_results_%split_train_score
   write(*,'(*(es25.16e3,1x))')real(search%best_index_-1,dp),search%best_score_
   v=search%predict_mutable(q);a=reshape(v,[size(v),1]);score=search%score_mutable(q,y(:9))
   v=search%predict_mutable(q);b=reshape(v,[size(v),1])
  end if
  write(*,'(*(es25.16e3,1x))')a,score,b
  names=frozen%get_feature_names_out()
 case(4,7)
  allocate(combined%transformer_list(2));combined%transformer_list(1)%name='left';combined%transformer_list(2)%name='right'
  combined%transformer_list(1)%weight=2;combined%transformer_list(2)%weight=.5_dp
  if(kind==4)then
   allocate(combined%transformer_list(1)%model,source=frozen)
   allocate(combined%transformer_list(2)%model,source=frozen)
   mapped=combined%fit_transform_mixed(xf);z=mapped%to_dense()
   a=combined%transform_mutable(q);b=combined%transform_mutable(q);names=combined%get_feature_names_out()
  else
   allocate(combined%transformer_list(1)%model,source=fresh)
   allocate(combined%transformer_list(2)%model,source=fresh)
   call combined%fit(x);call frozen%set_params(combined)
   call frozen%fit();z=frozen%transform_mutable(xf);a=frozen%transform_mutable(q);b=frozen%transform_mutable(q)
   names=frozen%get_feature_names_out()
  end if
 case(5,8)
  allocate(columns%transformers(2));columns%transformers(1)%name='left';columns%transformers(2)%name='right'
  columns%transformers(1)%columns=[1,2,3,4];columns%transformers(2)%columns=[4,3,2,1]
  if(kind==5)then
   allocate(columns%transformers(1)%model,source=frozen)
   allocate(columns%transformers(2)%model,source=frozen)
   mapped=columns%fit_transform_mixed(xf);z=mapped%to_dense()
   a=columns%transform_mutable(q);b=columns%transform_mutable(q);names=columns%get_feature_names_out()
  else
   allocate(columns%transformers(1)%model,source=fresh)
   allocate(columns%transformers(2)%model,source=fresh)
   call columns%fit(x);call frozen%set_params(columns)
   call frozen%fit();z=frozen%transform_mutable(xf);a=frozen%transform_mutable(q);b=frozen%transform_mutable(q)
   names=frozen%get_feature_names_out()
  end if
 case(6)
  allocate(inner%steps(1));inner%steps(1)%name='impute';allocate(inner%steps(1)%model,source=fresh)
  call inner%fit(x);call frozen%set_params(inner);call frozen%fit()
  z=frozen%transform_mutable(xf);a=frozen%transform_mutable(q);b=frozen%transform_mutable(q)
  names=frozen%get_feature_names_out()
 end select
 if(kind/=3.and.kind/=9)write(*,'(*(es25.16e3,1x))')z,a,b
 c=frozen%transform_mutable(q);write(*,'(*(es25.16e3,1x))')c
 write(*,'(*(i0,1x))')frozen%bridge_features(),imputer%n_iter_,merge(1,0,frozen%has_method('fit_transform'))
 do i=1,size(names)
  write(*,'(a)')'#'//names(i)%text
 end do
end program
