program reference_sequential_composed_base_driver
 use sklearn_common,only:dp
 use sklearn_sequential_selection,only:sequential_feature_selector
 use sklearn_pipeline,only:pipeline
 use sklearn_iterative_impute,only:iterative_imputer
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_linear_model,only:ridge,logistic_regression
 use sklearn_tree,only:decision_tree_classifier
 use sklearn_sparse,only:csr_from_dense
 use sklearn_csc,only:csc_from_csr
 use sklearn_model_selection,only:kfold
 implicit none
 type(sequential_feature_selector)::selector
 type(pipeline)::base,nested
 type(iterative_imputer)::imputer
 type(standard_scaler)::scaler
 type(ridge)::reg
 type(logistic_regression)::clf
 type(decision_tree_classifier)::tree
 type(kfold)::splitter
 real(dp)::x(30,4),y(30),ym(30,2)
 integer::labels(30),multilabel(30,2),task,seed,prefix,backward,storage,scorer,weighted,i,j,u
 real(dp),allocatable::mapped(:,:),inverse(:,:),fit_weight(:),score_weight(:)
 logical,allocatable::mask(:)
 character(1024)::path
 call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
 read(u,*)task,seed,prefix,backward,storage,scorer,weighted;close(u)
 do i=1,30
  do j=1,4
   x(i,j)=sin(i*j*.71_dp)+cos(i*(j+1)*.19_dp)
  end do
 end do
 y=3*x(:,2)-x(:,4);ym(:,1)=y;ym(:,2)=-x(:,2)+4*x(:,4)
 labels=merge(1,0,y>0);multilabel=merge(1,0,ym>0)
 if(prefix>0)then
  do i=1,30
   if(mod(i,4)==0)x(i,1)=-99
   if(mod(i,5)==0)x(i,3)=-99
  end do
 end if
 imputer%missing_is_nan=.false.;imputer%missing_values=-99;imputer%max_iter=2;imputer%tol=0
 imputer%sample_posterior=prefix==2;imputer%random_state=seed
 reg%alpha=.5_dp;reg%solver='lsqr';reg%tol=1.e-12_dp
 clf%c=.8_dp;clf%solver='lbfgs';clf%tol=1.e-10_dp;clf%max_iter=500
 tree%random_state=seed;tree%max_depth=3
 allocate(base%steps(2));base%steps(1)%name='prefix';base%steps(2)%name='tail'
 if(prefix==0)then
  scaler%with_mean=.false.;allocate(base%steps(1)%model,source=scaler)
 else
  allocate(base%steps(1)%model,source=imputer)
 endif
 select case(task)
 case(0,2);allocate(base%steps(2)%model,source=reg)
 case(1);allocate(base%steps(2)%model,source=clf)
 case(3);allocate(base%steps(2)%model,source=tree)
 end select
 ! Alternate nesting independently of task and storage.
 if(mod(seed+prefix+scorer+backward,2)==0)then
  allocate(nested%steps(1));nested%steps(1)%name='inner';allocate(nested%steps(1)%model,source=base)
  allocate(selector%estimator,source=nested)
 else
  allocate(selector%estimator,source=base)
 endif
 selector%cv=3;selector%n_features_to_select=2
 splitter%n_splits=3;selector%cv_splits=splitter%split(30)
 if(backward==1)selector%direction='backward'
 if(scorer==1)then
  select case(task)
  case(0,2);selector%scoring='neg_mean_squared_error'
  case(1);selector%scoring='roc_auc'
  case(3);selector%scoring='f1_macro'
  end select
 end if
 if(scorer==2)then
  select case(task)
  case(0,2);selector%scoring='r2'
  case(1);selector%scoring='neg_log_loss'
  case(3);selector%scoring='average_precision'
  end select
 endif
 if(weighted>0)fit_weight=[(1._dp+.1_dp*mod(i,7),i=1,30)]
 if(weighted==1)score_weight=fit_weight
 select case(storage)
 case(0)
  select case(task)
  case(0);call selector%fit(x,y,sample_weight=fit_weight,cv_sample_weight=score_weight)
  case(1);call selector%fit(x,labels,sample_weight=fit_weight,cv_sample_weight=score_weight)
  case(2);call selector%fit(x,ym,sample_weight=fit_weight,cv_sample_weight=score_weight)
  case(3);call selector%fit(x,multilabel,sample_weight=fit_weight,cv_sample_weight=score_weight)
  end select
 case(1)
  select case(task)
  case(0);call selector%fit(csr_from_dense(x),y,sample_weight=fit_weight,cv_sample_weight=score_weight)
  case(1);call selector%fit(csr_from_dense(x),labels,sample_weight=fit_weight,cv_sample_weight=score_weight)
  case(2);call selector%fit(csr_from_dense(x),ym,sample_weight=fit_weight,cv_sample_weight=score_weight)
  case(3);call selector%fit(csr_from_dense(x),multilabel,sample_weight=fit_weight,cv_sample_weight=score_weight)
  end select
 case(2)
  select case(task)
  case(0);call selector%fit(csc_from_csr(csr_from_dense(x)),y,sample_weight=fit_weight,cv_sample_weight=score_weight)
  case(1);call selector%fit(csc_from_csr(csr_from_dense(x)),labels,sample_weight=fit_weight,cv_sample_weight=score_weight)
  case(2);call selector%fit(csc_from_csr(csr_from_dense(x)),ym,sample_weight=fit_weight,cv_sample_weight=score_weight)
  case(3);call selector%fit(csc_from_csr(csr_from_dense(x)),multilabel,sample_weight=fit_weight,cv_sample_weight=score_weight)
  end select
 end select
 mask=selector%get_support();mapped=selector%transform(x(:7,:));inverse=selector%inverse_transform(mapped)
 write(*,'(*(i0,1x))')merge(1,0,mask),selector%get_support_indices()-1,selector%n_features_in_,selector%n_features_to_select_
 write(*,'(*(es25.16e3,1x))')mapped,inverse
end program
