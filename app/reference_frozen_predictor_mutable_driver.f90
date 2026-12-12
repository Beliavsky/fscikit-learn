program reference_frozen_predictor_mutable_driver
 use sklearn_common,only:dp
 use sklearn_iterative_impute,only:iterative_imputer
 use sklearn_pipeline,only:pipeline
 use sklearn_frozen,only:frozen_estimator
 use sklearn_linear_model,only:ridge,logistic_regression
 use sklearn_tree,only:decision_tree_classifier
 use sklearn_decomposition,only:pca
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_search,only:grid_search_cv
 use sklearn_multioutput,only:multioutput_probability
 use sklearn_response_storage,only:matrix_prediction
 use sklearn_sparse,only:csr_from_dense
 implicit none
 type(pipeline),target::child
 type(pipeline)::outer
 type(frozen_estimator),target::frozen,nested
 type(iterative_imputer)::imputer
 type(ridge)::reg
 type(logistic_regression)::clf
 type(decision_tree_classifier)::tree
 type(pca)::projection
 type(standard_scaler)::scaler
 type(grid_search_cv)::search
 type(matrix_prediction)::metadata
 type(multioutput_probability),allocatable::prob(:)
 real(dp)::x(24,4),q(9,4),y(24),ym(24,2),w(9),score
 real(dp),allocatable::a(:),b(:,:),c(:,:)
 integer::labels(24),multi(24,2),kind,seed,posterior,variant,i,j,u,k
 integer,allocatable::predicted(:),matrix(:,:)
 character(1024)::path
 call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
 read(u,*)kind,seed,posterior,variant;close(u)
 do i=1,24
  do j=1,4
   x(i,j)=sin(.17_dp*i*j)+.03_dp*j
  end do
  y(i)=x(i,1)-.7_dp*x(i,2)+x(i,3);ym(i,:)=[y(i),x(i,2)+.2_dp*x(i,4)]
  labels(i)=merge(1,0,y(i)>0);multi(i,:)=[mod(i,2),mod(i/2,2)]
  if(kind==8)multi(i,2)=mod(i,3)
  if(mod(i,3)==0)x(i,1)=-99
  if(mod(i,4)==0)x(i,3)=-99
 end do
 if(variant==1.and.kind/=12)x(:,4)=-99
 q=x(:9,:);w=[(1._dp+.1_dp*i,i=1,9)]
 imputer%missing_is_nan=.false.;imputer%missing_values=-99;imputer%max_iter=2;imputer%tol=0
 imputer%sample_posterior=posterior==1;imputer%random_state=seed
 if(variant==1)then
  imputer%initial_strategy='constant';imputer%fill_value=.25_dp;imputer%add_indicator=.true.
 end if
 reg%alpha=.5_dp;reg%solver='lsqr';reg%tol=1.e-12_dp
 clf%c=.7_dp;clf%solver='lbfgs';clf%tol=1.e-10_dp;clf%max_iter=300
 tree%max_depth=3;tree%random_state=seed;projection%n_components=2;projection%svd_solver='full'
 scaler%with_mean=.false.
 allocate(child%steps(2));child%steps(1)%name='prefix';child%steps(2)%name='tail'
 if(kind==12)then
  allocate(child%steps(1)%model,source=scaler)
 else
  allocate(child%steps(1)%model,source=imputer)
 end if
 select case(kind)
 case(4,5,11);allocate(child%steps(2)%model,source=clf);call child%fit(x,labels)
 case(6);allocate(child%steps(2)%model,source=reg);call child%fit(x,ym)
 case(7,8);allocate(child%steps(2)%model,source=tree);call child%fit(x,multi)
 case(9);allocate(child%steps(2)%model,source=projection);call child%fit(x)
 case default
  allocate(child%steps(2)%model,source=reg)
  if(kind==12)then
   call child%fit(csr_from_dense(x),y)
  else
   call child%fit(x,y)
  end if
 end select
 frozen%estimator=>child;nested%estimator=>frozen
 call frozen%fit('ignored',-1,sample_weight=-99)
 metadata=frozen%bridge_metadata()
 if(allocated(metadata%array_classes))then
  write(*,'(*(i0,1x))')size(metadata%array_classes),metadata%array_classes
 else
  write(*,'(i0)')-1
 end if
 if(allocated(metadata%classes))then
  write(*,'(i0)')size(metadata%classes)
  do i=1,size(metadata%classes)
   write(*,'(*(i0,1x))')size(metadata%classes(i)%values),metadata%classes(i)%values
  end do
 else
  write(*,'(i0)')-1
 end if
 if(kind==3.or.kind==5.or.kind==10.or.kind==11.or.kind==12)then
  allocate(outer%steps(1));outer%steps(1)%name='fixed';allocate(outer%steps(1)%model,source=frozen)
  if(kind==5.or.kind==11)then
   call outer%fit(x,labels)
  else if(kind==12)then
   call outer%fit(csr_from_dense(x),y)
  else
   call outer%fit(x,y)
  end if
 end if
 select case(kind)
 case(1,2,3,12)
  if(kind==12)then
   a=frozen%predict_mutable(csr_from_dense(q))
  else
   a=frozen%predict_mutable(q)
  end if
  write(*,'(*(es25.16e3,1x))')a
  a=child%predict_mutable(q);write(*,'(*(es25.16e3,1x))')a
  if(kind==2)then
   a=nested%predict_mutable(q);score=nested%score_mutable(q,y(:9),w)
  else if(kind==3.or.kind==12)then
   a=outer%predict_mutable(q);score=outer%score_mutable(q,y(:9),w)
  else
   a=frozen%predict_mutable(q);score=frozen%score_mutable(q,y(:9),w)
  end if
  write(*,'(*(es25.16e3,1x))')a,score
 case(4,5)
  predicted=frozen%predict_class_mutable(q);write(*,'(*(i0,1x))')predicted
  b=child%predict_proba_mutable(q);write(*,'(*(es25.16e3,1x))')b
  if(kind==5)then
   b=outer%predict_proba_mutable(q);c=outer%predict_log_proba_mutable(q)
   write(*,'(*(es25.16e3,1x))')b,c
   b=outer%decision_function_mutable(q);score=outer%score_mutable(q,labels(:9),w)
  else
   b=nested%predict_proba_mutable(q);c=nested%predict_log_proba_mutable(q)
   write(*,'(*(es25.16e3,1x))')b,c
   b=nested%decision_function_mutable(q);score=nested%score_mutable(q,labels(:9),w)
  end if
  write(*,'(*(es25.16e3,1x))')b,score
 case(6)
  b=frozen%predict_matrix_mutable(q);c=child%predict_matrix_mutable(q)
  write(*,'(*(es25.16e3,1x))')b,c
  score=nested%score_mutable(q,ym(:9,:),w);b=nested%predict_matrix_mutable(q)
  write(*,'(*(es25.16e3,1x))')score,b
 case(7,8)
  matrix=frozen%predict_class_matrix_mutable(q);write(*,'(*(i0,1x))')matrix
  prob=frozen%predict_proba_multioutput_mutable(q);call dump(prob)
  prob=nested%predict_log_proba_multioutput_mutable(q);call dump(prob)
  if(kind==7)then
   score=frozen%score_mutable(q,multi(:9,:),w);write(*,'(*(es25.16e3,1x))')score
  end if
 case(9)
  a=frozen%score_samples_mutable(q);write(*,'(*(es25.16e3,1x))')a
  score=nested%score_mutable(q);write(*,'(*(es25.16e3,1x))')score
  a=child%score_samples_mutable(q);write(*,'(*(es25.16e3,1x))')a
 case(10,11,13)
  if(kind==13)then
   allocate(search%estimator,source=frozen)
  else
   allocate(search%estimator,source=outer)
  end if
  search%cv=3;search%return_train_score=.true.;allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(0))
  if(variant==1.or.kind==11)then
   allocate(search%scorers(2));search%scorers(1)%name='first';search%scorers(2)%name='second';search%refit_metric='first'
   search%scorers(1)%scoring='neg_mean_squared_error';search%scorers(2)%scoring='neg_root_mean_squared_error'
   if(kind==11)then
    search%scorers(1)%scoring='neg_log_loss';search%scorers(2)%scoring='roc_auc'
   end if
  end if
  if(kind==11)then
   call search%fit(x,labels)
  else
   call search%fit(x,y)
  end if
  do k=1,size(search%cv_results_%mean_test_score,2)
   write(*,'(*(es25.16e3,1x))')search%cv_results_%split_test_score(:,:,k),search%cv_results_%mean_test_score(:,k),search%cv_results_%std_test_score(:,k),real(search%cv_results_%rank_test_score(:,k),dp),search%cv_results_%split_train_score(:,:,k)
  end do
  write(*,'(*(es25.16e3,1x))')real(search%best_index_-1,dp),search%best_score_
  if(kind==11)then
   predicted=search%predict_class_mutable(q);write(*,'(*(i0,1x))')predicted
   score=search%score_mutable(q,labels(:9));b=search%predict_proba_mutable(q)
   write(*,'(*(es25.16e3,1x))')score,b
  else
   a=search%predict_mutable(q);score=search%score_mutable(q,y(:9));write(*,'(*(es25.16e3,1x))')a,score
  end if
 end select
contains
 subroutine dump(values)
  type(multioutput_probability),intent(in)::values(:)
  integer::j
  do j=1,size(values)
   write(*,'(*(es25.16e3,1x))')values(j)%values
  end do
 end subroutine
end program
