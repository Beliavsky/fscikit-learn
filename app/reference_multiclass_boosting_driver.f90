program reference_multiclass_boosting_driver
  use sklearn_common, only: dp,require
  use sklearn_multiclass
  use sklearn_hist_gradient_boosting, only: hist_gradient_boosting_classifier,hist_gradient_boosting_regressor
  use sklearn_classic_gradient_boosting, only: gradient_boosting_classifier,gradient_boosting_regressor
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  implicit none
  type(one_vs_rest_classifier) :: ovr
  type(one_vs_one_classifier) :: ovo
  type(output_code_classifier) :: code
  type(hist_gradient_boosting_classifier) :: hc
  type(hist_gradient_boosting_regressor) :: hr
  type(gradient_boosting_classifier) :: gc
  type(gradient_boosting_regressor) :: gr
  class(*), allocatable :: base
  real(dp), allocatable :: x(:,:),q(:,:),clean(:,:),clean_q(:,:),w(:),sw(:),response(:,:),matrix(:,:),raw(:,:),pred(:,:)
  integer, allocatable :: target(:,:),truth(:,:),classes(:),labels(:),indicator(:,:),prefit_y(:)
  integer :: seed,mode,family,kind,variant,n,p,m,t,want_proba,want_decision,i,j
  real(dp) :: score
  read(*,*) seed,mode,family,kind,variant,n,p,m,t,want_proba,want_decision
  allocate(x(n,p),q(m,p),w(n),sw(m),target(n,t),truth(m,t),prefit_y(n))
  do i=1,n
    read(*,*) x(i,:),target(i,:),w(i)
    prefit_y(i)=merge(-5,8,mod(i,2)==1)
  end do
  do i=1,m
    read(*,*) q(i,:),truth(i,:),sw(i)
  end do
  clean=x;clean_q=q
  where(.not.ieee_is_finite(clean)) clean=0
  where(.not.ieee_is_finite(clean_q)) clean_q=0
  hc%max_iter=4;hc%min_samples_leaf=3;hc%max_bins=16;hc%max_depth=2
  hc%learning_rate=.2_dp;hc%random_state=seed+11
  hr%max_iter=4;hr%min_samples_leaf=3;hr%max_bins=16;hr%max_depth=2
  hr%learning_rate=.2_dp;hr%random_state=seed+11
  gc%n_estimators=4;gc%max_depth=2;gc%min_samples_leaf=3;gc%learning_rate=.2_dp;gc%random_state=seed+11
  gr%n_estimators=4;gr%max_depth=2;gr%min_samples_leaf=3;gr%learning_rate=.2_dp;gr%random_state=seed+11
  if(variant>0) then
    hc%categorical_indices=[3];hr%categorical_indices=[3]
  end if
  if(variant==2) then
    hc%monotonic_cst=[1,0,0,-1];hr%monotonic_cst=[1,0,0,-1]
    hc%interaction_cst='pairwise';hr%interaction_cst='pairwise';hc%class_weight='balanced'
    hr%loss='absolute_error';gr%loss='absolute_error';gc%subsample=.8_dp;gr%subsample=.8_dp
  end if
  if(variant>0) then
    hc%warm_start=.true.;hr%warm_start=.true.;gc%warm_start=.true.;gr%warm_start=.true.
    select case(family)
    case(0)
      hc%max_iter=8;call hc%fit(clean,prefit_y,w);hc%max_iter=4
    case(1)
      hr%max_iter=8;call hr%fit(clean,sin(real([(i,i=1,n)],dp)),w);hr%max_iter=4
    case(2)
      gc%n_estimators=8;call gc%fit(clean,prefit_y,w);gc%n_estimators=4
    case(3)
      gr%n_estimators=8;call gr%fit(clean,sin(real([(i,i=1,n)],dp)),w);gr%n_estimators=4
    end select
  end if
  select case(family)
  case(0);allocate(base,source=hc)
  case(1);allocate(base,source=hr)
  case(2);allocate(base,source=gc)
  case(3);allocate(base,source=gr)
  end select
  select case(mode)
  case(0)
    if(variant==1) then
      if(kind==3) then
        call ovr%fit(x,target,base,w)
      else
        call ovr%fit(x,target(:,1),base,w)
      end if
    else
      if(kind==3) then
        call ovr%fit(x,target,base)
      else
        call ovr%fit(x,target(:,1),base)
      end if
    end if
    classes=ovr%classes_
    if(kind==3) then
      indicator=ovr%predict_indicator(q);score=ovr%score(q,truth,sw)
      call emit('indicator',real(indicator,dp))
    else
      labels=ovr%predict(q);score=ovr%score(q,truth(:,1),sw)
      call emit('prediction',reshape(real(labels,dp),[m,1]))
    end if
    if(want_proba==1) then
      response=ovr%predict_proba(q);call emit('probability',response)
    end if
    if(want_decision==1) then
      response=ovr%decision_function(q);call emit('decision',response)
    end if
  case(1)
    if(variant==1) then
      call ovo%fit(x,target(:,1),base,w)
    else
      call ovo%fit(x,target(:,1),base)
    end if
    classes=ovo%classes_;ovr%estimators_=ovo%estimators_;labels=ovo%predict(q);score=ovo%score(q,truth(:,1),sw)
    call emit('prediction',reshape(real(labels,dp),[m,1]))
    response=ovo%decision_function(q);call emit('decision',response)
  case(2)
    code%random_state=seed
    if(variant==1) then
      call code%fit(x,target(:,1),base,w)
    else
      call code%fit(x,target(:,1),base)
    end if
    classes=code%classes_;ovr%estimators_=code%estimators_;labels=code%predict(q);score=code%score(q,truth(:,1),sw)
    call emit('prediction',reshape(real(labels,dp),[m,1]));call emit('code_book',code%code_book_)
  end select
  call emit('classes',reshape(real(classes,dp),[size(classes),1]))
  call emit('metadata',reshape(real([size(classes),size(ovr%estimators_),p],dp),[1,3]))
  call emit('score',reshape([score],[1,1]))
  allocate(raw(m,size(ovr%estimators_)),pred(m,size(ovr%estimators_)))
  do j=1,size(ovr%estimators_)
    if(ovr%estimators_(j)%constant_) then
      raw(:,j)=ovr%estimators_(j)%constant_value_;pred(:,j)=ovr%estimators_(j)%constant_value_
      call emit('head_state',reshape(real([1,ovr%estimators_(j)%constant_value_,0],dp),[1,3]))
    else
      call model_response(ovr%estimators_(j)%estimator_,q,matrix,response)
      raw(:,j)=matrix(:,1);pred(:,j)=response(:,1)
      call model_state(ovr%estimators_(j)%estimator_,'head_state')
    end if
  end do
  call emit('head_raw',raw);call emit('head_predict',pred)
  call model_state(base,'caller_state')
  if(variant>0) then
    call model_response(base,clean_q,matrix,response);call emit('caller_raw',matrix);call emit('caller_predict',response)
  end if
contains
  subroutine emit(name,values)
    character(*), intent(in) :: name
    real(dp), intent(in) :: values(:,:)
    integer :: row
    write(*,*) name,shape(values)
    do row=1,size(values,1)
      write(*,'(*(es26.17e3,1x))') values(row,:)
    end do
  end subroutine
  subroutine model_state(model,name)
    class(*), intent(in) :: model
    character(*), intent(in) :: name
    integer :: count
    count=0
    select type(model)
    type is(hist_gradient_boosting_classifier);count=model%n_iter_
    type is(hist_gradient_boosting_regressor);count=model%n_iter_
    type is(gradient_boosting_classifier);count=model%n_estimators_
    type is(gradient_boosting_regressor);count=model%n_estimators_
    end select
    call emit(name,reshape(real([0,0,count],dp),[1,3]))
  end subroutine
  subroutine model_response(model,features,raw,prediction)
    class(*), intent(in) :: model
    real(dp), intent(in) :: features(:,:)
    real(dp), allocatable, intent(out) :: raw(:,:),prediction(:,:)
    select type(model)
    type is(hist_gradient_boosting_classifier)
      raw=model%decision_function(features);prediction=reshape(real(model%predict(features),dp),[size(features,1),1])
    type is(hist_gradient_boosting_regressor)
      prediction=reshape(model%predict(features),[size(features,1),1]);raw=prediction
    type is(gradient_boosting_classifier)
      raw=model%decision_function(features);prediction=reshape(real(model%predict(features),dp),[size(features,1),1])
    type is(gradient_boosting_regressor)
      prediction=reshape(model%predict(features),[size(features,1),1]);raw=prediction
    end select
  end subroutine
end program
