program reference_mlp_selector_driver
 use sklearn,only:dp,mlp_classifier,mlp_regressor,sgd_classifier,sgd_regressor,select_from_model
 use sklearn_naive_bayes,only:gaussian_nb
 use sklearn_common,only:require,unique_labels
 use,intrinsic::iso_fortran_env,only:int64
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 implicit none
 type(select_from_model)::model
 type(mlp_classifier)::classifier
 type(mlp_regressor)::regressor
 type(gaussian_nb)::bayes
 type(sgd_classifier)::sgdc
 type(sgd_regressor)::sgdr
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
 classifier%hidden_layer_sizes=[4];classifier%activation='tanh';classifier%solver=solver;classifier%random_state=42
 classifier%max_iter=4;classifier%batch_size=7;classifier%shuffle=shuffle/=0;classifier%alpha=.01_dp
 classifier%learning_rate_init=.02_dp;classifier%tol=1.e-8_dp;classifier%n_iter_no_change=100
 classifier%momentum=.4_dp;classifier%warm_start=warm/=0;classifier%early_stopping=early/=0
 regressor%hidden_layer_sizes=[4];regressor%activation='tanh';regressor%solver=solver;regressor%random_state=42
 regressor%max_iter=4;regressor%batch_size=7;regressor%shuffle=shuffle/=0;regressor%alpha=.01_dp
 regressor%learning_rate_init=.02_dp;regressor%tol=1.e-8_dp;regressor%n_iter_no_change=100
 regressor%momentum=.4_dp;regressor%warm_start=warm/=0;regressor%early_stopping=early/=0
 sgdc%loss='log_loss';sgdc%max_iter=4;sgdc%tol=-1;sgdc%shuffle=.false.;sgdc%warm_start=warm/=0
 sgdc%learning_rate='constant';sgdc%eta0=.02_dp;sgdc%random_state=42
 sgdr%max_iter=4;sgdr%tol=-1;sgdr%shuffle=.false.;sgdr%warm_start=warm/=0
 sgdr%learning_rate='constant';sgdr%eta0=.02_dp;sgdr%random_state=42
 select case(task)
 case(0);allocate(prototype,source=classifier)
 case(1);allocate(prototype,source=regressor)
 case(2);allocate(prototype,source=sgdc)
 case(3);allocate(prototype,source=sgdr)
 case(4);allocate(prototype,source=bayes)
 end select
 if(task==0.or.task==2.or.task==4)then
  if(form/=0.and.q>1)then
   classes=[(j-1,j=1,q)]
  else
   classes=unique_labels(yi(:,1))
  end if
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
   if(cmode/=1.and.((task==0.or.task==2.or.task==4).or.cmode==4))then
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
  if((task==0.or.task==2.or.task==4).and.dtype==0)then
   call require(all(ieee_is_finite(y)),'classifier target contains NaN or infinity')
   call require(all(modulo(y,1._dp)==0),'classifier target must be integral')
  end if
  select type(base=>prototype)
  type is(mlp_classifier)
   if(form==0)then
    call base%fit(query_training(),yi(:,1))
   else
    call base%fit(query_training(),yi)
   end if
  type is(mlp_regressor)
   if(form==0)then
    call base%fit(query_training(),y(:,1))
   else
    call base%fit(query_training(),y)
   end if
  type is(gaussian_nb);call base%fit(query_training(),yi(:,1))
  type is(sgd_classifier)
   call require(form==0.or.q==1,'SGDClassifier training requires a vector or column target')
   call base%fit(query_training(),yi(:,1))
  type is(sgd_regressor)
   call require(form==0.or.q==1,'SGDRegressor training requires a vector or column target')
   call base%fit(query_training(),y(:,1))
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
  if(task==0.and.(variant==3.or.variant==13.or.variant==14))then
   select type(base=>model%estimator_)
   type is(mlp_classifier)
    call emit(base%predict_proba(query));call emit(base%score(x,yi))
   end select
  end if
 end subroutine
 subroutine state(base)
  class(*),intent(in)::base
  integer::k
  select type(base)
  type is(mlp_classifier)
   call emit([base%n_iter_,int(base%t_),base%n_outputs_,base%n_features_in_]);call emit(base%classes_)
   do k=1,size(base%layers_);call emit(base%layers_(k)%weights);call emit(base%layers_(k)%bias);end do
   if(allocated(base%loss_curve_))call emit(base%loss_curve_)
  type is(mlp_regressor)
   call emit([base%n_iter_,int(base%t_),base%n_outputs_,base%n_features_in_])
   do k=1,size(base%layers_);call emit(base%layers_(k)%weights);call emit(base%layers_(k)%bias);end do
   if(allocated(base%loss_curve_))call emit(base%loss_curve_)
  type is(gaussian_nb)
   call emit(base%classes_);call emit(base%theta_);call emit(base%var_)
   call emit(base%class_count_);call emit(base%class_prior_)
  type is(sgd_classifier)
   call emit([real(base%n_iter_,dp),base%t_]);call emit(base%coef_);call emit(base%intercept_)
  type is(sgd_regressor)
   call emit([real(base%n_iter_,dp),base%t_]);call emit(base%coef_);call emit(base%intercept_)
  end select
 end subroutine
 subroutine importance(base,values,matrix)
  class(*),intent(in)::base
  real(dp),allocatable,intent(out)::values(:,:)
  logical,intent(out)::matrix
  real(dp),allocatable::raw(:,:)
  select type(base)
  type is(mlp_classifier);raw=transpose(base%layers_(1)%weights)
  type is(mlp_regressor);raw=transpose(base%layers_(1)%weights)
  type is(gaussian_nb);raw=base%theta_
  type is(sgd_classifier);raw=base%coef_
  type is(sgd_regressor);raw=reshape(base%coef_,[1,size(base%coef_)])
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
