program reference_categorical_compat_driver
 use sklearn_common,only:dp,require,unique_labels
 use sklearn_naive_bayes,only:categorical_nb
 use sklearn_voting,only:voting_classifier,voting_estimator
 use sklearn_bagging,only:bagging_classifier
 use sklearn_stacking,only:stacking_classifier
 use sklearn_threshold,only:fixed_threshold_classifier,tuned_threshold_classifier_cv
 use sklearn_self_training,only:self_training_classifier
 use sklearn_model_selection_features,only:select_from_model
 use sklearn_linear_model,only:logistic_regression
 use,intrinsic::iso_fortran_env,only:int64
 implicit none
 type(categorical_nb)::cat,second,core
 type(voting_estimator)::bases(2)
 type(voting_classifier)::vote
 type(bagging_classifier)::bag
 type(stacking_classifier)::stack
 type(fixed_threshold_classifier)::fixed
 type(tuned_threshold_classifier_cv)::tuned
 type(self_training_classifier)::self
 type(select_from_model)::selector
 type(logistic_regression)::final
 real(dp),allocatable::x(:,:),query(:,:),row(:),weights(:),w(:)
 integer,allocatable::y(:),declared(:),classes(:),ids(:),train(:)
 integer::family,op,warm,weighted,config,n,p,nc,cmode,i,j,lo,hi
 interface emit
  procedure emit_r1,emit_r2,emit_i1,emit_r0
 end interface
 read(*,*)family,op,warm,weighted,config,n,p,nc,cmode
 if(nc>0)then
  allocate(classes(nc));read(*,*)classes
 end if
 allocate(x(n,p),query(7,p),y(n));read(*,*)y
 do i=1,n;call bits(row,p);x(i,:)=row;end do
 do i=1,7;call bits(row,p);query(i,:)=row;end do
 if(weighted/=0)call bits(weights,n)
 cat%alpha=.4_dp;cat%min_categories=5
 select case(config)
 case(1)
  allocate(cat%class_prior(nc));cat%class_prior=1._dp/nc
  if(nc==2)cat%class_prior=[.3_dp,.7_dp]
 case(2);cat%fit_prior=.false.
 case(3);cat%alpha=0
 case(4);cat%alpha=0;cat%force_alpha=.false.
 case(5);cat%min_categories=0;cat%min_categories_per_feature=[(j+2,j=1,p)]
 case(6);allocate(cat%class_prior(nc));cat%class_prior=0
 case(7);cat%alpha=1.e-12_dp
 case(8);cat%min_categories=0
 end select
 second=cat;second%alpha=1.1_dp
 ids=[(i,i=1,n)];train=ids
 if(family==6)train=pack(ids,y/=-1)
 if(warm/=0.or.(family==4.and.op==1).or.(family==7.and.(op==1.or.op==3)))then
  call cat%fit(x(train,:),y(train))
 end if
 select case(family)
 case(0)
  core=cat
  if(op==0.or.op==2.or.op==4)then
   call core%fit(x,y,weights);call stage()
   if(op==4)then
    call core%fit(x,y,weights);call stage()
   end if
  end if
  if(op==1.or.op==2.or.op==3)then
   do i=1,3
    lo=1+(i-1)*n/3;hi=i*n/3
    if(allocated(w))deallocate(w)
    if(allocated(weights))w=weights(lo:hi)
    if(allocated(declared))deallocate(declared)
    if(allocated(classes))then
     declared=classes;if(cmode==6.and.i>1)declared=classes+100
    end if
    call core%partial_fit(x(lo:hi,:),y(lo:hi),classes=declared,sample_weight=w);call stage()
   end do
   if(op==3)then
    call core%fit(x,y,weights);call stage()
   end if
  end if
 case(1,3)
  bases(1)%name='first';bases(2)%name='second'
  allocate(bases(1)%estimator,source=cat);allocate(bases(2)%estimator,source=second)
  if(family==1)then
   vote%voting='hard';if(op==1)vote%voting='soft'
   vote%weights=[.3_dp,.7_dp];call vote%fit(x,y,bases,weights)
   call emit(vote%classes_);call emit(vote%predict(query));call emit(vote%score(query,spread(vote%classes_(1),1,7)))
   if(op==1)call emit(vote%predict_proba(query))
   call emit(vote%transform(query))
   do j=1,size(vote%estimators_);call state(vote%estimators_(j)%estimator);end do
  else
   final%c=.8_dp;final%tol=1.e-10_dp;final%max_iter=500
   stack%cv=3;stack%passthrough=op==1
   call stack%fit(x,y,bases,final_estimator=final,sample_weight=weights)
   call emit(stack%classes_);call emit(stack%predict(query));call emit(stack%predict_proba(query))
   call emit(stack%transform(query))
   do j=1,size(stack%estimators_);call state(stack%estimators_(j)%estimator);end do
  end if
 case(2)
  bag%n_estimators=3;bag%random_state=42;bag%max_samples=n*3/4;bag%max_features=p-1;bag%bootstrap_features=op==1
  call bag%fit(x,y,cat,weights)
  call emit(bag%classes_);call emit(bag%predict(query));call emit(bag%predict_proba(query));call emit(bag%seeds_)
  do j=1,size(bag%estimators_)
   call emit(bag%estimators_features_(j)%values-1);call emit(bag%estimators_samples_(j)%values-1)
   call state(bag%estimators_(j)%estimator)
  end do
 case(4)
  fixed%prefit=op==1;fixed%threshold=.6_dp;call fixed%fit(x,y,cat,weights)
  call emit(fixed%classes_);call emit(fixed%predict(query));call emit(fixed%predict_proba(query));call state(fixed%estimator_)
 case(5)
  tuned%cv=3;tuned%n_thresholds=5;tuned%store_cv_results=.true.
  call tuned%fit(x,y,cat,weights)
  call emit(tuned%classes_);call emit(tuned%predict(query));call emit(tuned%predict_proba(query))
  call emit([tuned%best_threshold_,tuned%best_score_]);call emit(tuned%thresholds_);call emit(tuned%mean_test_score_)
  call state(tuned%estimator_)
 case(6)
  self%max_iter=3;self%threshold=.75_dp
  if(op==1)then
   self%criterion='k_best';self%k_best=3
  end if
  call require(.not.allocated(weights),'self-training has no native fit-weight routing')
  call self%fit(x,y,cat)
  call emit([self%n_iter_]);call emit(self%classes_);call emit(self%transduction_);call emit(self%labeled_iter_)
  call emit(self%predict(query));call emit(self%predict_proba(query));call emit(self%predict_log_proba(query))
  call state(self%estimator_)
 case(7)
  allocate(selector%estimator,source=cat);selector%prefit=op==1.or.op==3
  selector%importance_getter='callback';selector%importance_func=>importance
  if(op<=1)then
   call selector%fit(x,y,sample_weight=weights)
  else
   do i=1,3
    lo=1+(i-1)*n/3;hi=i*n/3
    if(allocated(w))deallocate(w)
    if(allocated(weights))w=weights(lo:hi)
    call selector%partial_fit(x(lo:hi,:),y(lo:hi),classes=classes,sample_weight=w)
   end do
  end if
  call emit(selector%get_support_indices()-1);call emit(selector%feature_importances())
  call emit(selector%threshold_value());call emit(selector%transform(query));call state(selector%estimator_)
 end select
 call emit([merge(1,0,allocated(cat%classes_))])
 if(allocated(cat%classes_))call state(cat)
 call emit(y);call emit(x)
contains
 subroutine stage()
  call state(core)
  call emit(core%joint_log_likelihood(query));call emit(core%predict_log_proba(query))
  call emit(core%predict_proba(query));call emit(core%predict(query))
  call emit(core%score(query,spread(core%classes_(1),1,7)))
 end subroutine
 subroutine state(base)
  class(*),intent(in)::base
  integer::k
  select type(base)
  type is(categorical_nb)
   call emit([base%n_features_in_,size(base%classes_)]);call emit(base%classes_);call emit(base%n_categories_)
   call emit(base%class_count_);call emit(base%class_log_prior_)
   call emit([(size(base%category_count_(k)%values,2),k=1,size(base%category_count_))])
   do k=1,size(base%category_count_)
    call emit(base%category_count_(k)%values);call emit(base%feature_log_prob_(k)%values)
   end do
  end select
 end subroutine
 subroutine importance(base,values,matrix)
  class(*),intent(in)::base
  real(dp),allocatable,intent(out)::values(:,:)
  logical,intent(out)::matrix
  integer::k,j
  matrix=.true.
  select type(base)
  type is(categorical_nb)
   allocate(values(size(base%classes_),base%n_features_in_))
   values=0
   do k=1,base%n_features_in_
    do j=1,size(base%category_count_(k)%values,2)
     values(:,k)=values(:,k)+real(j-1,dp)*base%category_count_(k)%values(:,j)
    end do
   end do
  end select
 end subroutine
 subroutine bits(values,n)
  real(dp),allocatable,intent(out)::values(:)
  integer,intent(in)::n
  integer(int64)::raw(n)
  read(*,*)raw;values=transfer(raw,[0._dp],n)
 end subroutine
 subroutine emit_r1(values)
  real(dp),intent(in)::values(:)
  write(*,*)values
 end subroutine
 subroutine emit_r2(values)
  real(dp),intent(in)::values(:,:)
  write(*,*)values
 end subroutine
 subroutine emit_i1(values)
  integer,intent(in)::values(:)
  write(*,*)values
 end subroutine
 subroutine emit_r0(value)
  real(dp),intent(in)::value
  write(*,*)value
 end subroutine
end program
