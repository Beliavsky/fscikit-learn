program reference_multioutput_boosting_driver
  use sklearn_common, only: dp,require
  use sklearn_multioutput
  use sklearn_hist_gradient_boosting, only: hist_gradient_boosting_regressor,hist_gradient_boosting_classifier
  use sklearn_classic_gradient_boosting, only: gradient_boosting_regressor,gradient_boosting_classifier
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  implicit none
  type(multi_output_regressor) :: reg,holder
  type(multi_output_classifier) :: clf
  type(regressor_chain) :: rchain
  type(classifier_chain) :: cchain
  type(hist_gradient_boosting_regressor) :: hr
  type(hist_gradient_boosting_classifier) :: hc
  type(gradient_boosting_regressor) :: gr
  type(gradient_boosting_classifier) :: gc
  type(multioutput_probability), allocatable :: probabilities(:)
  class(*), allocatable :: base
  real(dp), allocatable :: x(:,:),q(:,:),y(:,:),truth(:,:),w(:),sw(:),clean(:,:),clean_q(:,:),response(:,:),probe(:,:)
  integer, allocatable :: cy(:,:),ctruth(:,:),labels(:,:),order(:),prefit_y(:)
  integer :: seed,wrapper,family,variant,scenario,n,p,m,t,method,cv,ordering,i,j,count
  real(dp) :: score
  character(40) :: name
  character(20), parameter :: methods(5)=[character(20) :: 'predict','predict_proba','decision_function', &
    'predict_log_proba','preference']
  read(*,*) seed,wrapper,family,variant,scenario,n,p,m,t,method,cv,ordering
  allocate(x(n,p),q(m,p),y(n,t),truth(m,t),cy(n,t),ctruth(m,t),w(n),sw(m),prefit_y(n))
  do i=1,n
    read(*,*) x(i,:),y(i,:),w(i)
    prefit_y(i)=merge(-5,8,mod(i,2)==1)
  end do
  do i=1,m
    read(*,*) q(i,:),truth(i,:),sw(i)
  end do
  cy=nint(y);ctruth=nint(truth);clean=x;clean_q=q
  where(.not.ieee_is_finite(clean)) clean=0
  where(.not.ieee_is_finite(clean_q)) clean_q=0
  hr%max_iter=4;hr%min_samples_leaf=3;hr%max_bins=16;hr%max_depth=2
  hr%learning_rate=.2_dp;hr%random_state=seed+11
  hc%max_iter=4;hc%min_samples_leaf=3;hc%max_bins=16;hc%max_depth=2
  hc%learning_rate=.2_dp;hc%random_state=seed+11
  gr%n_estimators=4;gr%max_depth=2;gr%min_samples_leaf=3;gr%learning_rate=.2_dp;gr%random_state=seed+11
  gc%n_estimators=4;gc%max_depth=2;gc%min_samples_leaf=3;gc%learning_rate=.2_dp;gc%random_state=seed+11
  if(variant>0) then
    hr%categorical_indices=[3];hc%categorical_indices=[3]
  end if
  if(variant==2) then
    hr%loss='absolute_error';gr%loss='absolute_error';hc%class_weight='balanced'
    hr%interaction_cst='pairwise';hc%interaction_cst='pairwise'
    gr%subsample=.8_dp;gc%subsample=.8_dp
    if(wrapper==3) gc%loss='exponential'
    if(wrapper==0) hr%monotonic_cst=[1,0,0,-1]
    if(wrapper==2.and.scenario/=0) hc%monotonic_cst=[1,0,0,-1]
  end if
  if(variant>0) then
    hr%warm_start=.true.;hc%warm_start=.true.;gr%warm_start=.true.;gc%warm_start=.true.
    if(wrapper<2) then
      if(family==0) then
        hr%max_iter=8;call hr%fit(clean,sin(real([(i,i=1,n)],dp)),w);hr%max_iter=4
      else
        gr%n_estimators=8;call gr%fit(clean,sin(real([(i,i=1,n)],dp)),w);gr%n_estimators=4
      end if
    else
      if(family==0) then
        hc%max_iter=8;call hc%fit(clean,prefit_y,w);hc%max_iter=4
      else
        gc%n_estimators=8;call gc%fit(clean,prefit_y,w);gc%n_estimators=4
      end if
    end if
  end if
  if(wrapper<2) then
    if(family==0) then
      allocate(base,source=hr)
    else
      allocate(base,source=gr)
    end if
  else
    if(family==0) then
      allocate(base,source=hc)
    else
      allocate(base,source=gc)
    end if
  end if
  if(ordering==1) then
    rchain%order=[(i,i=t,1,-1)];cchain%order=rchain%order
  else if(ordering==2) then
    rchain%random_order=.true.;cchain%random_order=.true.
  end if
  rchain%cv=cv;cchain%cv=cv;rchain%random_state=seed;cchain%random_state=seed
  if(method==4) then
    cchain%chain_methods=[character(20) :: 'predict_log_proba','decision_function','predict_proba']
  else
    cchain%chain_method=methods(method+1)
  end if
  select case(wrapper)
  case(0)
    if(variant==1) then
      call reg%fit(x,y,base,w)
    else
      call reg%fit(x,y,base)
    end if
    response=reg%predict(q);score=reg%score(q,truth,sw);holder%estimators_=reg%estimators_
    call emit('prediction',response)
  case(1)
    if(variant==1) then
      call rchain%fit(x,y,base,w)
    else
      call rchain%fit(x,y,base)
    end if
    response=rchain%predict(q);score=rchain%score(q,truth,sw);holder%estimators_=rchain%estimators_
    order=rchain%order_;call emit('prediction',response);call emit('order',reshape(real(order,dp),[1,t]))
  case(2)
    if(variant==1) then
      call clf%fit(x,cy,base,w)
    else
      call clf%fit(x,cy,base)
    end if
    labels=clf%predict(q);score=clf%score(q,ctruth);holder%estimators_=clf%estimators_
    call emit('prediction',real(labels,dp));probabilities=clf%predict_proba(q)
    do j=1,t
      write(name,'(a,i0)') 'probability_',j;call emit(trim(name),probabilities(j)%values)
    end do
  case(3)
    if(variant==1) then
      call cchain%fit(x,cy,base,w)
    else
      call cchain%fit(x,cy,base)
    end if
    labels=cchain%predict(q);score=cchain%score(q,ctruth);holder%estimators_=cchain%estimators_
    call emit('prediction',real(labels,dp));response=cchain%predict_proba(q);call emit('probability',response)
    response=cchain%decision_function(q);call emit('decision',response)
    order=cchain%order_;call emit('order',reshape(real(order,dp),[1,t]))
    count=0
    do i=1,4
      if(trim(cchain%chain_method_)==trim(methods(i))) count=i
    end do
    call emit('chain_method',reshape(real([count],dp),[1,1]))
  end select
  call emit('score',reshape([score],[1,1]));call emit('metadata',reshape(real([p,t],dp),[1,2]))
  do j=1,t
    if(wrapper==1.or.wrapper==3) then
      allocate(probe(m,p+j-1));probe(:,:p)=q
      do i=1,j-1
        probe(:,p+i)=.17_dp*i
      end do
    else
      probe=q
    end if
    write(name,'(a,i0)') 'head_state_',j;call state(holder%estimators_(j)%estimator_,trim(name))
    if(wrapper>=2) then
      call class_responses(holder%estimators_(j)%estimator_,probe,j)
    else
      select type(model=>holder%estimators_(j)%estimator_)
      type is(hist_gradient_boosting_regressor);response=reshape(model%predict(probe),[m,1])
      type is(gradient_boosting_regressor);response=reshape(model%predict(probe),[m,1])
      end select
      write(name,'(a,i0)') 'head_predict_',j;call emit(trim(name),response)
    end if
    deallocate(probe)
  end do
  call state(base,'caller_state')
contains
  subroutine emit(key,values)
    character(*), intent(in) :: key
    real(dp), intent(in) :: values(:,:)
    integer :: row
    write(*,*) key,shape(values)
    do row=1,size(values,1)
      write(*,'(*(es26.17e3,1x))') values(row,:)
    end do
  end subroutine
  subroutine state(model,key)
    class(*), intent(in) :: model
    character(*), intent(in) :: key
    integer :: iterations,features
    select type(model)
    type is(hist_gradient_boosting_regressor);iterations=model%n_iter_;features=model%n_features_in_
    type is(hist_gradient_boosting_classifier);iterations=model%n_iter_;features=model%n_features_in_
    type is(gradient_boosting_regressor);iterations=model%n_estimators_;features=model%n_features_in_
    type is(gradient_boosting_classifier);iterations=model%n_estimators_;features=model%n_features_in_
    end select
    call emit(key,reshape(real([iterations,features],dp),[1,2]))
  end subroutine
  subroutine class_responses(model,features,index)
    class(*), intent(in) :: model
    real(dp), intent(in) :: features(:,:)
    integer, intent(in) :: index
    real(dp), allocatable :: prob(:,:),decision(:,:),pred(:,:)
    integer, allocatable :: classes(:)
    character(40) :: key
    select type(model)
    type is(hist_gradient_boosting_classifier)
      prob=model%predict_proba(features);decision=model%decision_function(features);classes=model%classes_
      pred=reshape(real(model%predict(features),dp),[size(features,1),1])
    type is(gradient_boosting_classifier)
      prob=model%predict_proba(features);decision=model%decision_function(features);classes=model%classes_
      pred=reshape(real(model%predict(features),dp),[size(features,1),1])
    end select
    write(key,'(a,i0)') 'head_probability_',index;call emit(trim(key),prob)
    write(key,'(a,i0)') 'head_decision_',index;call emit(trim(key),decision)
    write(key,'(a,i0)') 'head_predict_',index;call emit(trim(key),pred)
    write(key,'(a,i0)') 'head_classes_',index;call emit(trim(key),reshape(real(classes,dp),[1,size(classes)]))
  end subroutine
end program
