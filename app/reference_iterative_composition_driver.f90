program reference_iterative_composition_driver
 use sklearn_common,only:dp
 use sklearn_iterative_impute,only:iterative_imputer
 use sklearn_pipeline,only:pipeline
 use sklearn_feature_composition,only:feature_union,column_transformer
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_feature_extraction,only:feature_string
 use sklearn_preprocessing,only:standard_scaler,simple_imputer
 use sklearn_linear_model,only:ridge,logistic_regression
 use sklearn_tree,only:decision_tree_classifier
 use sklearn_multioutput,only:multioutput_probability
 use sklearn_search,only:grid_search_cv
 use sklearn_parameter_space,only:param
 implicit none
 type(iterative_imputer)::imputer
 type(pipeline)::graph,inner,prefix
 type(feature_union)::combined
 type(column_transformer)::columns
 type(composition_matrix)::mapped
 type(standard_scaler)::scaler
 type(simple_imputer)::simple
 type(ridge)::r
 type(logistic_regression)::logistic
 type(decision_tree_classifier)::tree
 type(grid_search_cv)::search
 type(feature_string),allocatable::names(:)
 type(multioutput_probability),allocatable::prob(:)
 real(dp)::score,x(24,4),q(7,4),y(24),yq(7),ym(24,2),ymq(7,2),w(7)
 real(dp),allocatable::z(:,:),a(:,:),b(:,:),values(:),decision(:,:)
 integer::labels(24),lq(7),multi(24,2),mq(7,2)
 integer,allocatable::predicted(:),classes(:,:)
 integer::kind,seed,variant,posterior,i,j,unit
 character(1024)::path
 call get_command_argument(1,path);open(newunit=unit,file=trim(path),status='old')
 read(unit,*)kind,seed,variant,posterior;close(unit)
 do i=1,24
  do j=1,4
   x(i,j)=sin(.17_dp*i*j)+.03_dp*j
  end do
  y(i)=x(i,1)-.7_dp*x(i,2)+x(i,3);labels(i)=merge(1,0,y(i)>0)
  ym(i,:)=[y(i),x(i,2)+.2_dp*x(i,4)];multi(i,:)=[mod(i,2),mod(i,3)]
  if(kind==10)multi(i,2)=mod(i/2,2)
  if(mod(i,3)==0)x(i,1)=-99
  if(mod(i,4)==0)x(i,3)=-99
  if(variant==1)x(i,4)=-99
 end do
 q=x(:7,:);yq=y(:7);ymq=ym(:7,:);lq=labels(:7);mq=multi(:7,:);w=[(1._dp+i*.1_dp,i=1,7)]
 imputer%missing_is_nan=.false.;imputer%missing_values=-99;imputer%max_iter=2;imputer%tol=0
 imputer%random_state=seed;imputer%sample_posterior=posterior==1
 if(variant==1)then
  imputer%initial_strategy='constant';imputer%fill_value=.25_dp;imputer%add_indicator=.true.
  imputer%imputation_order='random';imputer%n_nearest_features=2
 end if
 simple%missing_values=-99;scaler%with_mean=.false.;scaler%with_std=.false.
 r%alpha=.5_dp;r%solver='lsqr';r%tol=1.e-12_dp
 logistic%solver='lbfgs';logistic%c=.7_dp;logistic%tol=1.e-10_dp;logistic%max_iter=300
 tree%max_depth=3;tree%random_state=seed
 if(kind<=2.or.kind==8)then
  allocate(inner%steps(1));inner%steps(1)%name='impute';allocate(inner%steps(1)%model,source=imputer)
  if(kind==2)then
   allocate(graph%steps(1));graph%steps(1)%name='nested';allocate(graph%steps(1)%model,source=inner)
  else
   graph=inner
  end if
  if(kind==8)then
   allocate(search%estimator,source=graph);search%scorer_func=>copied_score;search%cv=3
   allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
   search%param_grid(1)%axes(1)%name='impute__max_iter';search%param_grid(1)%axes(1)%values=[param(0),param(2)]
   call search%fit(x,y)
   write(*,'(*(es25.16e3,1x))')search%cv_results_%mean_test_score,search%cv_results_%std_test_score,real(search%cv_results_%rank_test_score,dp)
   write(*,'(*(es25.16e3,1x))')real(search%best_index_-1,dp),search%best_score_
   a=search%transform_mutable(q);b=search%transform_mutable(q)
  else
   z=graph%fit_transform(x);a=graph%transform_mutable(q);b=graph%transform_mutable(q);names=graph%get_feature_names_out()
  end if
 else if(kind==3)then
  allocate(combined%transformer_list(2));combined%transformer_list(1)%name='impute';combined%transformer_list(2)%name='simple'
  combined%transformer_list(1)%weight=2;combined%transformer_list(2)%weight=.5_dp
  allocate(combined%transformer_list(1)%model,source=imputer);allocate(combined%transformer_list(2)%model,source=simple)
  mapped=combined%fit_transform_mixed(x);z=mapped%to_dense()
  a=combined%transform_mutable(q);b=combined%transform_mutable(q);names=combined%get_feature_names_out()
 else if(kind==12.or.kind==13)then
  if(kind==12)then
   allocate(inner%steps(1));inner%steps(1)%name='impute';allocate(inner%steps(1)%model,source=imputer)
   call inner%fit(x);a=inner%transform_mutable(q);b=inner%transform_mutable(q)
  else
   allocate(combined%transformer_list(2));combined%transformer_list(1)%name='impute';combined%transformer_list(2)%name='simple'
   allocate(combined%transformer_list(1)%model,source=imputer);allocate(combined%transformer_list(2)%model,source=simple)
   call combined%fit(x);a=combined%transform_mutable(q);b=combined%transform_mutable(q)
  end if
  allocate(columns%transformers(1));columns%transformers(1)%name='nested';columns%transformers(1)%columns=[1,3,4]
  if(kind==12)then
   allocate(columns%transformers(1)%model,source=inner)
  else
   allocate(columns%transformers(1)%model,source=combined)
  end if
  mapped=columns%fit_transform_mixed(x);z=mapped%to_dense()
  a=columns%transform_mutable(q);b=columns%transform_mutable(q);names=columns%get_feature_names_out()
 else if(kind==4)then
  allocate(columns%transformers(1));columns%transformers(1)%name='impute';columns%transformers(1)%columns=[1,3,4]
  allocate(columns%transformers(1)%model,source=imputer);columns%remainder%action='passthrough'
  mapped=columns%fit_transform_mixed(x);z=mapped%to_dense()
  a=columns%transform_mutable(q);b=columns%transform_mutable(q);names=columns%get_feature_names_out()
 else
  allocate(inner%steps(2));inner%steps(1)%name='impute';inner%steps(2)%name='tail'
  allocate(inner%steps(1)%model,source=imputer)
  if(kind==7)then
   allocate(inner%steps(2)%model,source=logistic)
  else if(kind==10.or.kind==11)then
   allocate(inner%steps(2)%model,source=tree)
  else
   allocate(inner%steps(2)%model,source=r)
  end if
  if(kind==6)then
   allocate(graph%steps(2));graph%steps(1)%name='scale';graph%steps(2)%name='nested'
   allocate(graph%steps(1)%model,source=scaler);allocate(graph%steps(2)%model,source=inner)
  else
   graph=inner
  end if
  select case(kind)
  case(7)
   call graph%fit(x,labels);predicted=graph%predict_class_mutable(q);write(*,'(*(es25.16e3,1x))')real(predicted,dp)
   a=graph%predict_proba_mutable(q);b=graph%predict_log_proba_mutable(q);decision=graph%decision_function_mutable(q)
   score=graph%score_mutable(q,lq,w);write(*,'(*(es25.16e3,1x))')decision,score
  case(9)
   call graph%fit(x,ym);a=graph%predict_matrix_mutable(q)
   score=graph%score_mutable(q,ymq,w);write(*,'(*(es25.16e3,1x))')score
   b=graph%predict_matrix_mutable(q)
  case(10,11)
   call graph%fit(x,multi);classes=graph%predict_class_matrix_mutable(q);write(*,'(*(es25.16e3,1x))')real(classes,dp)
   prob=graph%predict_proba_multioutput_mutable(q)
   do i=1,size(prob)
    write(*,'(*(es25.16e3,1x))')prob(i)%values
   end do
   prob=graph%predict_log_proba_multioutput_mutable(q)
   do i=1,size(prob)
    write(*,'(*(es25.16e3,1x))')prob(i)%values
   end do
   if(kind==10)then
    score=graph%score_mutable(q,mq,w);write(*,'(*(es25.16e3,1x))')score
   end if
  case default
   call graph%fit(x,y);values=graph%predict_mutable(q);write(*,'(*(es25.16e3,1x))')values
   score=graph%score_mutable(q,yq,w);write(*,'(*(es25.16e3,1x))')score
   values=graph%predict_mutable(q);write(*,'(*(es25.16e3,1x))')values
  end select
 end if
 if(allocated(z))write(*,'(*(es25.16e3,1x))')z
 if(allocated(a))write(*,'(*(es25.16e3,1x))')a
 if(allocated(b))write(*,'(*(es25.16e3,1x))')b
 if(allocated(names))then
  do i=1,size(names)
   write(*,'(a)')'NAME '//names(i)%text
  end do
 end if
contains
 real(dp)function copied_score(model,x,yr,yi)result(value)
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  type(pipeline)::working
  real(dp),allocatable::mapped(:,:)
  select type(model)
  type is(pipeline);working=model
  end select
  mapped=working%transform_mutable(x);value=-sum(mapped**2)/size(mapped)
 end function
end program
