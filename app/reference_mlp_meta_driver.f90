program reference_mlp_meta_driver
 use sklearn_compose,only:transformed_target_regressor
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_threshold,only:fixed_threshold_classifier,tuned_threshold_classifier_cv
 use sklearn_model_selection_features,only:select_from_model
 use sklearn_linear_model,only:logistic_regression
 use sklearn_neural_network,only:mlp_classifier,mlp_regressor
 use sklearn_voting,only:voting_classifier,voting_regressor,voting_estimator
 use sklearn_bagging,only:bagging_classifier,bagging_regressor
 use sklearn_stacking,only:stacking_classifier,stacking_regressor
 use sklearn_multioutput,only:multi_output_classifier,multi_output_regressor,classifier_chain, &
  regressor_chain,multioutput_probability,label_set
 use sklearn_common,only:require,dp
 use,intrinsic::iso_fortran_env,only:int64
 implicit none
 interface emit
  procedure emit_r1,emit_r2,emit_i1,emit_i2,emit_r0
 end interface
 type(transformed_target_regressor)::target
 type(standard_scaler)::scaler
 type(fixed_threshold_classifier)::fixed
 type(tuned_threshold_classifier_cv)::tuned
 type(select_from_model)::selector
 type(logistic_regression)::final_c
 type(mlp_classifier)::c,c2
 type(mlp_regressor)::r,r2
 type(voting_classifier)::vc
 type(voting_regressor)::vr
 type(bagging_classifier)::bc
 type(bagging_regressor)::br
 type(stacking_classifier)::sc
 type(stacking_regressor)::sr
 type(multi_output_classifier)::mc
 type(multi_output_regressor)::mr
 type(classifier_chain)::cc
 type(regressor_chain)::rc
 type(voting_estimator)::bases(2)
 type(multioutput_probability),allocatable::prob(:)
 type(label_set),allocatable::classes(:)
 real(dp),allocatable::x(:,:),y(:,:),row(:),w(:)
 integer,allocatable::labels(:,:)
 integer::family,task,n,p,q,warm,weighted,option,variant,i,j
 character(16)::solver
 read(*,*)family,task,n,p,q,warm,weighted,option,variant
 read(*,*)solver
 allocate(x(n,p),y(n,q));do i=1,n
  call bits(row,p);x(i,:)=row
 end do
 do i=1,q
  call bits(row,n);y(:,i)=row
 end do
 if(weighted/=0)call bits(w,n)
 labels=int(y)
 c%hidden_layer_sizes=[3];c%activation='tanh';c%solver=solver;c%random_state=42
 c%max_iter=4;c%batch_size=7;c%shuffle=.false.;c%alpha=.01_dp;c%learning_rate_init=.02_dp
 c%tol=1.e-8_dp;c%n_iter_no_change=100;c%momentum=.4_dp;c%warm_start=warm/=0
 r%hidden_layer_sizes=[3];r%activation='tanh';r%solver=solver;r%random_state=42
 r%max_iter=4;r%batch_size=7;r%shuffle=.false.;r%alpha=.01_dp;r%learning_rate_init=.02_dp
 r%tol=1.e-8_dp;r%n_iter_no_change=100;r%momentum=.4_dp;r%warm_start=warm/=0
 if(warm/=0.or.(family==2.and.option==2).or.(family==6.and.option==1).or.(family==7.and.option==2))then
  if(task==0)then
   call c%fit(x,labels(:,1))
  else
   call r%fit(x,y(:,1))
  end if
 end if
 c2=c;c2%alpha=.2_dp;r2=r;r2%alpha=.2_dp
 if(family<=2)then
  bases(1)%name='first';bases(2)%name='second'
  if(task==0)then
   allocate(bases(1)%estimator,source=c);allocate(bases(2)%estimator,source=c2)
  else
   allocate(bases(1)%estimator,source=r);allocate(bases(2)%estimator,source=r2)
  end if
 end if
 select case(family)
 case(0)
  if(option==2)bases(2)%drop=.true.
  if(task==0)then
   vc%voting='hard';if(option/=0)vc%voting='soft'
   if(variant==1)vc%weights=[.3_dp,.7_dp]
   call vc%fit(x,labels(:,1),bases,w)
   call emit(vc%predict(x));call emit(vc%score(x,labels(:,1)))
   if(vc%voting=='soft')call emit(vc%predict_proba(x))
   call emit(vc%transform(x))
   do i=1,size(vc%estimators_);call state(vc%estimators_(i)%estimator);end do
  else
   if(variant==1)vr%weights=[.3_dp,.7_dp]
   call vr%fit(x,y(:,1),bases,w)
   call emit(vr%predict(x));call emit(vr%score(x,y(:,1)));call emit(vr%transform(x))
   do i=1,size(vr%estimators_);call state(vr%estimators_(i)%estimator);end do
  end if
 case(1)
  bc%n_estimators=3;bc%random_state=51;bc%max_samples=21;bc%max_features=2
  bc%bootstrap=variant/=1;bc%bootstrap_features=variant==2;bc%oob_score=option==1
  bc%warm_start=option==2
  br%n_estimators=3;br%random_state=51;br%max_samples=21;br%max_features=2
  br%bootstrap=bc%bootstrap;br%bootstrap_features=bc%bootstrap_features;br%oob_score=bc%oob_score
  br%warm_start=bc%warm_start
  if(task==0)then
   call bc%fit(x,labels(:,1),c,w)
   if(option==2)then
    bc%n_estimators=5;call bc%fit(x,labels(:,1),c,w)
   end if
   call emit(bc%predict(x));call emit(bc%score(x,labels(:,1)));call emit(bc%predict_proba(x))
   if(option==1)then
    call emit(bc%oob_decision_function_);call emit(bc%oob_score_)
   end if
   call emit(bc%seeds_)
   do i=1,size(bc%estimators_)
    call emit(bc%estimators_features_(i)%values-1);call emit(bc%estimators_samples_(i)%values-1)
    call state(bc%estimators_(i)%estimator)
   end do
  else
   call br%fit(x,y(:,1),r,w)
   if(option==2)then
    br%n_estimators=5;call br%fit(x,y(:,1),r,w)
   end if
   call emit(br%predict(x));call emit(br%score(x,y(:,1)))
   if(option==1)then
    call emit(br%oob_prediction_);call emit(br%oob_score_)
   end if
   call emit(br%seeds_)
   do i=1,size(br%estimators_)
    call emit(br%estimators_features_(i)%values-1);call emit(br%estimators_samples_(i)%values-1)
    call state(br%estimators_(i)%estimator)
   end do
  end if
 case(2)
  final_c%tol=1.e-10_dp;final_c%max_iter=500
  sc%cv=3;sr%cv=3;sc%passthrough=option==1;sr%passthrough=sc%passthrough
  sc%prefit=option==2;sr%prefit=sc%prefit
  if(option==4)sc%stack_method='predict'
  if(option==5)sc%stack_method='decision_function'
  if(task==0)then
   if(option==3)then
    call sc%fit(x,labels(:,1),bases,final_estimator=c,sample_weight=w)
   else
    call sc%fit(x,labels(:,1),bases,final_estimator=final_c,sample_weight=w)
   end if
   call emit(sc%predict(x));call emit(sc%score(x,labels(:,1)));call emit(sc%predict_proba(x))
   call emit(sc%transform(x))
   do i=1,size(sc%estimators_);call state(sc%estimators_(i)%estimator);end do
   if(allocated(sc%cv_estimators_))then
    do j=1,size(sc%estimators_)
     do i=1,size(sc%cv_estimators_,1);call state(sc%cv_estimators_(i,j)%estimator);end do
    end do
   end if
   if(option==3)call state(sc%final_estimator_)
  else
   if(option==3)then
    call sr%fit(x,y(:,1),bases,final_estimator=r,sample_weight=w)
   else
    call sr%fit(x,y(:,1),bases,sample_weight=w)
   end if
   call emit(sr%predict(x));call emit(sr%score(x,y(:,1)));call emit(sr%transform(x))
   do i=1,size(sr%estimators_);call state(sr%estimators_(i)%estimator);end do
   if(allocated(sr%cv_estimators_))then
    do j=1,size(sr%estimators_)
     do i=1,size(sr%cv_estimators_,1);call state(sr%cv_estimators_(i,j)%estimator);end do
    end do
   end if
   if(option==3)call state(sr%final_estimator_)
  end if
 case(3)
  if(task==0)then
   allocate(classes(q));do j=1,q
    classes(j)%values=[0,1]
    if(variant==1)classes(j)%values=[0,1,2]
   end do
   if(option==1)then
    call mc%partial_fit(x(:15,:),labels(:15,:),c,classes,w)
    call mc%partial_fit(x(16:,:),labels(16:,:),classes=classes)
   else
    call mc%fit(x,labels,c,w)
    if(option==2)call mc%fit(x,labels,c,w)
    if(option==3)call mc%partial_fit(x,labels,classes=classes)
   end if
   call emit(mc%predict(x));call emit(mc%score(x,labels))
   prob=mc%predict_proba(x)
   do j=1,q;call emit(prob(j)%values);call state(mc%estimators_(j)%estimator_);end do
  else
   if(option==1)then
    call mr%partial_fit(x(:15,:),y(:15,:),r,w)
    call mr%partial_fit(x(16:,:),y(16:,:))
   else
    call mr%fit(x,y,r,w)
    if(option==2)call mr%fit(x,y,r,w)
    if(option==3)call mr%partial_fit(x,y)
   end if
   call emit(mr%predict(x));call emit(mr%score(x,y))
   do j=1,q;call state(mr%estimators_(j)%estimator_);end do
  end if
 case(4)
  if(option==1)then
   cc%cv=3;rc%cv=3
  end if
  if(option==2)then
   cc%order=[(q-i,i=0,q-1)];rc%order=cc%order
  end if
  if(option==3)then
   cc%random_order=.true.;rc%random_order=.true.;cc%random_state=51;rc%random_state=51
  end if
  if(option==4)cc%chain_method='predict_proba'
  if(option==5)cc%chain_method='predict_log_proba'
  if(option==6)cc%chain_method='decision_function'
  if(task==0)then
   call cc%fit(x,labels,c,w)
   call emit(cc%predict(x));call emit(cc%score(x,labels));call emit(cc%predict_proba(x))
   call emit(cc%order_-1)
   do j=1,q;call state(cc%estimators_(j)%estimator_);end do
  else
   call rc%fit(x,y,r,w)
   call emit(rc%predict(x));call emit(rc%score(x,y));call emit(rc%order_-1)
   do j=1,q;call state(rc%estimators_(j)%estimator_);end do
  end if
 case(5)
  allocate(target%regressor,source=r)
  if(option/=2)allocate(target%transformer,source=scaler)
  if(q==1)then
   call target%fit(x,y(:,1),w)
   call emit(target%predict(x));call emit(target%score(x,y(:,1)))
  else
   call target%fit(x,y,w)
   call emit(target%predict_matrix(x));call emit(target%score(x,y))
  end if
  call state(target%regressor_)
 case(6)
  if(option==4)then
   tuned%cv=3;tuned%n_thresholds=9;tuned%store_cv_results=.true.
   call tuned%fit(x,labels(:,1),c,w)
   call emit(tuned%predict(x));call emit(tuned%score(x,labels(:,1)))
   call emit(tuned%predict_proba(x));call emit(tuned%best_threshold_);call emit(tuned%best_score_)
   call emit(tuned%thresholds_);call emit(tuned%mean_test_score_);call state(tuned%estimator_)
  else
   fixed%prefit=option==1
   if(option==2)fixed%threshold=.4_dp
   if(option==3)fixed%response_method='decision_function'
   call fixed%fit(x,labels(:,1),c,w)
   call emit(fixed%predict(x));call emit(fixed%score(x,labels(:,1)))
   call emit(fixed%predict_proba(x));call state(fixed%estimator_)
  end if
 case(7)
  selector%prefit=option==2
  if(option/=0)then
   selector%importance_getter='callback';selector%importance_func=>importance
  end if
  if(task==0)then
   call selector%fit(x,labels(:,1),c,w)
  else
   call selector%fit(x,y(:,1),r,w)
  end if
  call emit(selector%get_support_indices()-1);call emit(selector%transform(x))
  call emit(selector%threshold_value());call state(selector%estimator_)
 end select
contains
 subroutine importance(model,values,matrix)
  class(*),intent(in)::model
  real(dp),allocatable,intent(out)::values(:,:)
  logical,intent(out)::matrix
  matrix=.false.
  select type(model)
  type is(mlp_classifier)
   values=reshape(sum(abs(model%layers_(1)%weights),dim=2),[1,model%n_features_in_])
  type is(mlp_regressor)
   values=reshape(sum(abs(model%layers_(1)%weights),dim=2),[1,model%n_features_in_])
  end select
 end subroutine
 subroutine emit_r1(v)
  real(dp),intent(in)::v(:)
  write(*,*)v
 end subroutine
 subroutine emit_r2(v)
  real(dp),intent(in)::v(:,:)
  write(*,*)v
 end subroutine
 subroutine emit_i1(v)
  integer,intent(in)::v(:)
  write(*,*)v
 end subroutine
 subroutine emit_i2(v)
  integer,intent(in)::v(:,:)
  write(*,*)v
 end subroutine
 subroutine emit_r0(v)
  real(dp),intent(in)::v
  write(*,*)v
 end subroutine
 subroutine bits(values,n)
  real(dp),allocatable,intent(out)::values(:)
  integer,intent(in)::n
  integer(int64)::raw(n)
  read(*,*)raw;values=transfer(raw,[0._dp],n)
 end subroutine
 subroutine state(model)
  class(*),intent(in)::model
  select type(model)
  type is(mlp_classifier)
   call emit([model%random_state,model%n_iter_,int(model%t_)]);if(allocated(model%loss_curve_))call emit(model%loss_curve_)
  type is(mlp_regressor)
   call emit([model%random_state,model%n_iter_,int(model%t_)]);if(allocated(model%loss_curve_))call emit(model%loss_curve_)
  end select
 end subroutine
end program
