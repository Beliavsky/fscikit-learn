program reference_incremental_multioutput_driver
 use sklearn_common,only:dp,require,unique_labels
 use sklearn_linear_model,only:perceptron,passive_aggressive_classifier,passive_aggressive_regressor
 use sklearn_naive_bayes,only:multinomial_nb,bernoulli_nb,complement_nb
 use sklearn_multioutput,only:multi_output_classifier,multi_output_regressor,multioutput_probability,label_set, &
  classifier_chain,regressor_chain
 use,intrinsic::iso_fortran_env,only:int64
 implicit none
 type(classifier_chain)::cc
 type(regressor_chain)::rc
 type(multi_output_classifier)::mc
 type(multi_output_regressor)::mr
 type(multinomial_nb)::mnb
 type(bernoulli_nb)::bnb
 type(complement_nb)::cnb
 type(perceptron)::perc
 type(passive_aggressive_classifier)::pac
 type(passive_aggressive_regressor)::par
 class(*),allocatable::prototype
 type(label_set),allocatable::declared(:),classes(:)
 type(multioutput_probability),allocatable::prob(:)
 real(dp),allocatable::x(:,:),y(:,:),query(:,:),row(:),weights(:),w(:),chunk(:,:)
 integer,allocatable::yi(:,:)
 integer::task,op,warm,weighted,cmode,response,early,shuffle,variant,n,p,q,i,j,lo,hi,width
 character(20)::solver
 interface emit
  procedure emit_r1,emit_r2,emit_i1,emit_i2,emit_r0
 end interface
 read(*,*)task,op,warm,weighted,cmode,response,early,shuffle,variant,n,p,q
 read(*,*)solver
 allocate(x(n,p),query(7,p),y(n,q))
 do i=1,n;call bits(row,p);x(i,:)=row;end do
 do i=1,7;call bits(row,p);query(i,:)=row;end do
 do j=1,q;call bits(row,n);y(:,j)=row;end do
 yi=int(y)
 if(weighted/=0)call bits(weights,n)
 mnb%alpha=.4_dp;bnb%alpha=.4_dp;cnb%alpha=.4_dp;bnb%binarize_threshold=.35_dp
 if(solver=='vector_alpha')then
  mnb%alpha_per_feature=[(real(j,dp)/10,j=1,p)]
  bnb%alpha_per_feature=mnb%alpha_per_feature;cnb%alpha_per_feature=mnb%alpha_per_feature
 end if
 if(solver=='prior')then
  mnb%class_prior=[.3_dp,.7_dp]
  if(variant==8)mnb%class_prior=[.2_dp,.3_dp,.5_dp]
  bnb%class_prior=mnb%class_prior;cnb%class_prior=mnb%class_prior
 end if
 if(solver=='no_prior')then
  mnb%fit_prior=.false.;bnb%fit_prior=.false.;cnb%fit_prior=.false.
 end if
 if(solver=='alternate')then
  cnb%norm=.true.;bnb%binarize=.false.
 end if
 perc%max_iter=4;perc%tol=-1;perc%shuffle=shuffle/=0;perc%warm_start=warm/=0
 perc%eta0=.1_dp;perc%penalty='l2';perc%alpha=.01_dp;perc%random_state=42;perc%early_stopping=early/=0
 pac%c=.7_dp;pac%max_iter=4;pac%tol=-1;pac%shuffle=shuffle/=0;pac%warm_start=warm/=0;pac%random_state=42
 pac%early_stopping=early/=0
 par%c=.7_dp;par%max_iter=4;par%tol=-1;par%shuffle=shuffle/=0;par%warm_start=warm/=0;par%random_state=42
 par%early_stopping=early/=0
 if(solver=='alternate')then
  perc%penalty='l1'
  pac%loss='squared_hinge';par%loss='squared_epsilon_insensitive'
 end if
 if(solver=='average')then
  pac%average=3;par%average=3
 end if
 if(solver=='balanced')then
  perc%class_weight_balanced=.true.;pac%class_weight_balanced=.true.
 end if
 select case(task)
 case(0);allocate(prototype,source=mnb)
 case(1);allocate(prototype,source=bnb)
 case(2);allocate(prototype,source=cnb)
 case(3);allocate(prototype,source=perc)
 case(4);allocate(prototype,source=pac)
 case(5);allocate(prototype,source=par)
 end select
 allocate(classes(q))
 do j=1,q;classes(j)%values=unique_labels(yi(:,j));end do
 if(warm/=0)then
  select type(base=>prototype)
  class is(multinomial_nb);call base%fit(x,yi(:,1))
  type is(perceptron);call base%fit(x,yi(:,1))
  type is(passive_aggressive_classifier);call base%fit(x,yi(:,1))
  type is(passive_aggressive_regressor);call base%fit(x,y(:,1))
  end select
 end if
 if(op>=10)then
  if(allocated(weights))w=weights
  if(op==14.or.op==15)then
   cc%cv=3;rc%cv=3
  end if
  if(op==16)then
   cc%random_order=.true.;rc%random_order=.true.;cc%random_state=42;rc%random_state=42
  end if
  if(op==11.or.op==15)cc%chain_method='decision_function'
  if(op==12)cc%chain_method='predict_proba'
  if(op==13)cc%chain_methods=[character(20)::'predict_proba','decision_function','predict']
  if(task<5)then
   call cc%fit(x,yi,prototype,w)
   call emit([cc%n_features_in_,cc%n_outputs_]);call emit(cc%order_-1)
   do j=1,size(cc%classes_);call emit(cc%classes_(j)%values);end do
   call emit(cc%predict(query));call emit(cc%score(x,yi))
   if(op==11.or.op==15)call emit(cc%decision_function(query))
   if(task<3.or.response==1)call emit(cc%predict_proba(query))
   do j=1,size(cc%estimators_);call state(cc%estimators_(j)%estimator_);end do
  else
   call rc%fit(x,y,prototype,w)
   call emit([rc%n_features_in_,rc%n_outputs_]);call emit(rc%order_-1)
   call emit(rc%predict(query));call emit(rc%score(x,y))
   do j=1,size(rc%estimators_);call state(rc%estimators_(j)%estimator_);end do
  end if
 end if
 if(op==0.or.op==2.or.op==4)then
  if(allocated(weights))w=weights
  call fit_all();call snapshot(q)
  if(op==4)then
   call fit_all();call snapshot(q)
  end if
 end if
 if(op==1.or.op==2.or.op==3.or.op==5.or.op==6)then
  do i=1,3
   lo=1+(i-1)*n/3;hi=i*n/3;width=q
   if(op==5.and.i>1)width=q-1
   if(op==6.and.i==1)width=q-1
   if(allocated(w))deallocate(w)
   if(allocated(weights))w=weights(lo:hi)
   if(allocated(declared))deallocate(declared)
   if(cmode/=1.and.task<5)then
    declared=classes
    if(cmode==2.or.(cmode==3.and.i>1))then
     do j=1,q;declared(j)%values=declared(j)%values+100;end do
    end if
    if(cmode==4)declared=declared(:q-1)
   end if
   chunk=x(lo:hi,:)
   if(response==2.and.i>1)chunk=chunk(:,:p-1)
   if(task<5)then
    call mc%partial_fit(chunk,yi(lo:hi,:width),estimator=prototype,classes=declared,sample_weight=w)
   else
    call mr%partial_fit(chunk,y(lo:hi,:width),estimator=prototype,sample_weight=w)
   end if
   call snapshot(width)
  end do
  if(op==3)then
   if(allocated(w))deallocate(w)
   if(allocated(weights))w=weights
  call fit_all();call snapshot(q)
  end if
 end if
 if(warm/=0)call state(prototype)
contains
 subroutine fit_all()
  if(task<5)then
   call mc%fit(x,yi,prototype,w)
  else
   call mr%fit(x,y,prototype,w)
  end if
 end subroutine
 subroutine snapshot(width)
  integer,intent(in)::width
  integer::k
  if(task<5)then
   call emit([mc%n_features_in_,mc%n_outputs_,merge(1,0,allocated(mc%classes_))])
   if(allocated(mc%classes_))then
    do k=1,size(mc%classes_);call emit(mc%classes_(k)%values);end do
   end if
   call emit(mc%predict(query));call emit(mc%score(x,yi(:,:width)))
   if(task<3.or.response==1)then
    prob=mc%predict_proba(query)
    do k=1,size(prob);call emit(prob(k)%classes);call emit(prob(k)%values);end do
   end if
   do k=1,size(mc%estimators_);call state(mc%estimators_(k)%estimator_);end do
  else
   call emit([mr%n_features_in_,mr%n_outputs_]);call emit(mr%predict(query))
   call emit(mr%score(x,y(:,:width)))
   do k=1,size(mr%estimators_);call state(mr%estimators_(k)%estimator_);end do
  end if
 end subroutine
 subroutine emit_i2(values)
  integer,intent(in)::values(:,:)
  write(*,*)values
 end subroutine
 subroutine state(base)
  class(*),intent(in)::base
  select type(base)
  class is(multinomial_nb)
   call emit(base%classes_);call emit(base%class_count_);call emit(base%feature_count_)
   call emit(base%feature_log_prob_);call emit(base%class_log_prior_)
  type is(perceptron)
   call emit([real(base%n_iter_,dp),base%t_]);call emit(base%classes_)
   call emit(base%coef_);call emit(base%intercept_)
  type is(passive_aggressive_classifier)
   call emit([real(base%n_iter_,dp),base%t_]);call emit(base%classes_)
   call emit(base%coef_);call emit(base%intercept_)
  type is(passive_aggressive_regressor)
   call emit([real(base%n_iter_,dp),base%t_]);call emit(base%coef_);call emit(base%intercept_)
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
