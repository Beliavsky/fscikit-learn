program reference_incremental_selector_driver
 use sklearn,only:dp,select_from_model,perceptron,passive_aggressive_classifier,passive_aggressive_regressor
 use sklearn_naive_bayes,only:multinomial_nb,bernoulli_nb,complement_nb
 use sklearn_common,only:require,unique_labels
 use,intrinsic::iso_fortran_env,only:int64
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 implicit none
 type(select_from_model)::model
 type(multinomial_nb)::mnb
 type(bernoulli_nb)::bnb
 type(complement_nb)::cnb
 type(perceptron)::perc
 type(passive_aggressive_classifier)::pac
 type(passive_aggressive_regressor)::par
 class(*),allocatable::prototype
 integer::task,form,dtype,op,warm,weighted,getter,cap,cmode,early,shuffle,n,p,q,i,j,lo,hi,variant
 integer::cap_calls=0
 integer,allocatable::yi(:,:),classes(:),declared(:)
 real(dp),allocatable::x(:,:),y(:,:),query(:,:),row(:),weights(:),w(:),z(:,:)
 real(dp)::order,cutoff
 character(20)::solver,threshold
 interface emit
  procedure emit_r1,emit_r2,emit_i1,emit_r0
 end interface
 read(*,*)task,form,dtype,op,warm,weighted,getter,cap,cmode,early,shuffle,variant,n,p,q
 read(*,*)solver,threshold
 call bits(row,2);order=row(1);cutoff=row(2)
 allocate(x(n,p),query(7,p),y(n,q))
 do i=1,n;call bits(row,p);x(i,:)=row;end do
 do i=1,7;call bits(row,p);query(i,:)=row;end do
 do j=1,q;call bits(row,n);y(:,j)=row;end do
 allocate(yi(n,q));yi=0
 do j=1,q
  do i=1,n
   if(ieee_is_finite(y(i,j)))then
    if(abs(y(i,j))<real(huge(1),dp))yi(i,j)=int(y(i,j))
   end if
  end do
 end do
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
 if(task<5)then
  classes=unique_labels(yi(:,1))
 else
  classes=[0,1]
 end if
 if(warm/=0.or.op>=5)call pretrain()
 allocate(model%estimator,source=prototype)
 model%prefit=op>=5;model%norm_order=order;model%threshold=threshold;model%numeric_threshold=cutoff
 if(cap==-2)then
  model%max_features_func=>feature_cap
 else
  model%max_features=cap
 end if
 if(getter/=2)then
  model%importance_getter='callback';model%importance_func=>importance
 end if
 if(op==0.or.op==1.or.op==3.or.op==5)then
  if(allocated(weights))w=weights
  call fit_all(op==1);call snapshot()
 end if
 if(op==2.or.op==3.or.op==4.or.op==6)then
  do i=1,3
   lo=1+(i-1)*n/3;hi=i*n/3
   if(allocated(weights))w=weights(lo:hi)
   if(cmode/=1.and.((task<5).or.cmode==4))then
    declared=classes
    if(cmode==2.or.(cmode==3.and.i>1))declared=classes+100
   end if
   if(variant==10.and.i==2)then
    x=x(:,:p-1)
   end if
   call partial_chunk(lo,hi);call snapshot()
  end do
  if(op==4)then
   if(allocated(weights))w=weights
   call fit_all(.false.);call snapshot()
  end if
 end if
 call emit([cap_calls])
 if(warm/=0.or.op>=5)call state(prototype)
contains
 subroutine pretrain()
  call require(op>=5.or.form==0.or.q==1,'incremental base training requires a vector or column target')
  if(task<5.and.dtype==0)then
   call require(all(ieee_is_finite(y)),'classifier target contains NaN or infinity')
   call require(all(modulo(y,1._dp)==0),'classifier target must be integral')
  end if
  select type(base=>prototype)
  class is(multinomial_nb);call base%fit(query_training(),yi(:,1))
  type is(perceptron);call base%fit(query_training(),yi(:,1))
  type is(passive_aggressive_classifier);call base%fit(query_training(),yi(:,1))
  type is(passive_aggressive_regressor);call base%fit(query_training(),y(:,1))
  end select
 end subroutine
 function query_training()result(training)
  real(dp),allocatable::training(:,:)
  training=x
  ! Invalid prefit-only X must not corrupt the already trained prototype.
  if(variant==9)training=0
 end function
 subroutine fit_all(transform)
  logical,intent(in)::transform
  if(form==0)then
   if(dtype==1)then
    if(transform)then
     z=model%fit_transform(x,yi(:,1),sample_weight=w)
    else
     call model%fit(x,yi(:,1),sample_weight=w)
    end if
   else
    if(transform)then
     z=model%fit_transform(x,y(:,1),sample_weight=w)
    else
     call model%fit(x,y(:,1),sample_weight=w)
    end if
   end if
  else
   if(dtype==1)then
    if(transform)then
     z=model%fit_transform(x,yi,sample_weight=w)
    else
     call model%fit(x,yi,sample_weight=w)
    end if
   else
    if(transform)then
     z=model%fit_transform(x,y,sample_weight=w)
    else
     call model%fit(x,y,sample_weight=w)
    end if
   end if
  end if
  if(transform)call emit(z)
 end subroutine
 subroutine partial_chunk(lo,hi)
  integer,intent(in)::lo,hi
  real(dp),allocatable::chunk(:,:)
  chunk=x(lo:hi,:)
  if(variant==11.and.i>1)chunk=reshape([real(dp)::],[0,size(x,2)])
  if(form==0)then
   if(dtype==1)then
    call model%partial_fit(chunk,yi(lo:hi,1),classes=declared,sample_weight=w)
   else
    call model%partial_fit(chunk,y(lo:hi,1),classes=declared,sample_weight=w)
   end if
  else
   if(dtype==1)then
    call model%partial_fit(chunk,yi(lo:hi,:),classes=declared,sample_weight=w)
   else
    call model%partial_fit(chunk,y(lo:hi,:),classes=declared,sample_weight=w)
   end if
  end if
 end subroutine
 subroutine snapshot()
  call emit(model%get_support_indices()-1);call emit(model%feature_importances())
  call emit(model%threshold_value());call emit(model%transform(query))
  call state(model%estimator_)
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
 subroutine importance(base,values,matrix)
  class(*),intent(in)::base
  real(dp),allocatable,intent(out)::values(:,:)
  logical,intent(out)::matrix
  real(dp),allocatable::raw(:,:)
  select type(base)
  class is(multinomial_nb);raw=base%feature_log_prob_
  type is(perceptron);raw=base%coef_
  type is(passive_aggressive_classifier);raw=base%coef_
  type is(passive_aggressive_regressor);raw=reshape(base%coef_,[1,size(base%coef_)])
  end select
  matrix=getter==1
  if(matrix)then
   values=raw
  else
   values=reshape(sum(abs(raw),dim=1),[1,size(raw,2)])
  end if
 end subroutine
 integer function feature_cap(data)result(count)
  real(dp),intent(in)::data(:,:)
  cap_calls=cap_calls+1;count=size(data,2)/2
 end function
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
