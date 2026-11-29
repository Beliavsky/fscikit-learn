program reference_boosting_ensembles_driver
  use sklearn_common,only:dp
  use sklearn_voting,only:voting_classifier,voting_regressor,voting_estimator
  use sklearn_stacking,only:stacking_classifier,stacking_regressor
  use sklearn_hist_gradient_boosting,only:hist_gradient_boosting_classifier,hist_gradient_boosting_regressor
  use sklearn_classic_gradient_boosting,only:gradient_boosting_classifier,gradient_boosting_regressor
  implicit none
  type(voting_classifier)::vc
  type(voting_regressor)::vr
  type(stacking_classifier)::sc
  type(stacking_regressor)::sr
  type(voting_estimator)::bases(3)
  type(hist_gradient_boosting_classifier)::hc,fc
  type(hist_gradient_boosting_regressor)::hr,fr
  type(gradient_boosting_classifier)::gc
  type(gradient_boosting_regressor)::gr
  real(dp),allocatable::x(:,:),q(:,:),y(:),w(:),p(:,:),a(:,:)
  integer,allocatable::labels(:),encoded(:),prediction(:)
  integer::seed,kind,family,variant,method,k,n,m,d,i,b,f,j
  logical::classifier,weighted,prefit
  read(*,*)seed,kind,family,variant,method,k,n,m,d
  allocate(x(n,d),q(m,d),y(n),w(n),labels(n),encoded(n))
  do i=1,n
    read(*,*)x(i,:),y(i),w(i)
  end do
  do i=1,m
    read(*,*)q(i,:)
  end do
  classifier=mod(kind,2)==0;weighted=mod(variant,2)==1;prefit=variant>=4
  labels=nint(y);encoded=0
  if(classifier) then
    do i=1,n
      do j=1,k
        if(labels(i)==7*j-12) encoded(i)=j-1
      end do
    end do
  end if
  hc%max_iter=3;hc%max_depth=2;hc%min_samples_leaf=3;hc%max_bins=16;hc%random_state=seed
  hr%max_iter=3;hr%max_depth=2;hr%min_samples_leaf=3;hr%max_bins=16;hr%random_state=seed
  gc%n_estimators=3;gc%max_depth=2;gc%min_samples_leaf=3;gc%random_state=seed
  gr%n_estimators=3;gr%max_depth=2;gr%min_samples_leaf=3;gr%random_state=seed
  hc%warm_start=.true.;hr%warm_start=.true.;gc%warm_start=.true.;gr%warm_start=.true.
  if(family==0.and.variant>=2) then
    hc%categorical_indices=[3];hr%categorical_indices=[3]
  end if
  if(classifier) then
    if(family==0) then
      hc%max_iter=6;call hc%fit(x,encoded,w);hc%max_iter=3
    else
      gc%n_estimators=6;call gc%fit(x,encoded,w);gc%n_estimators=3
    end if
  else
    if(family==0) then
      hr%max_iter=6;call hr%fit(x,y,w);hr%max_iter=3
    else
      gr%n_estimators=6;call gr%fit(x,y,w);gr%n_estimators=3
    end if
  end if
  bases(1)%name='a';bases(2)%name='b';bases(3)%name='unused';bases(3)%drop=.true.
  do b=1,2
    if(classifier) then
      if(family==0) then
        allocate(bases(b)%estimator,source=hc)
      else
        allocate(bases(b)%estimator,source=gc)
      end if
    else
      if(family==0) then
        allocate(bases(b)%estimator,source=hr)
      else
        allocate(bases(b)%estimator,source=gr)
      end if
    end if
  end do
  select type(second=>bases(2)%estimator)
  type is(hist_gradient_boosting_classifier)
    second%max_depth=1
  type is(hist_gradient_boosting_regressor)
    second%max_depth=1
  type is(gradient_boosting_classifier)
    second%max_depth=1
  type is(gradient_boosting_regressor)
    second%max_depth=1
  end select
  fc%max_iter=3;fc%max_depth=2;fc%min_samples_leaf=3;fc%max_bins=16;fc%random_state=seed+13
  fr%max_iter=3;fr%max_depth=2;fr%min_samples_leaf=3;fr%max_bins=16;fr%random_state=seed+13
  sc%cv=3;sr%cv=3;sc%prefit=prefit;sr%prefit=prefit
  sc%passthrough=variant>=2;sr%passthrough=variant>=2
  sc%stack_method='auto'
  if(method==1)sc%stack_method='decision_function'
  if(method==2)sc%stack_method='predict'
  select case(kind)
  case(0)
    vc%voting='soft';if(method==1)vc%voting='hard'
    vc%weights=[1._dp,2._dp,999._dp]
    if(weighted)then
      call vc%fit(x,labels,bases,w)
    else
      call vc%fit(x,labels,bases)
    end if
    call emit('transform',vc%transform(q));call emit('prediction',real(reshape(vc%predict(q),[m,1]),dp))
    if(method/=1)call emit('probability',vc%predict_proba(q))
    call emit('classes',real(reshape(vc%classes_,[1,k]),dp))
    do b=1,2
      call state('child',b,vc%estimators_(b)%estimator)
    end do
  case(1)
    vr%weights=[1._dp,2._dp,999._dp]
    if(weighted)then
      call vr%fit(x,y,bases,w)
    else
      call vr%fit(x,y,bases)
    end if
    call emit('transform',vr%transform(q));call emit('prediction',reshape(vr%predict(q),[m,1]))
    do b=1,2
      call state('child',b,vr%estimators_(b)%estimator)
    end do
  case(2)
    if(weighted)then
      call sc%fit(x,labels,bases,fc,w)
    else
      call sc%fit(x,labels,bases,fc)
    end if
    call emit('transform',sc%transform(q));call emit('training',sc%training_meta_features_)
    call emit('prediction',real(reshape(sc%predict(q),[m,1]),dp))
    call emit('probability',sc%predict_proba(q));call emit('classes',real(reshape(sc%classes_,[1,k]),dp))
    do b=1,2
      call state('child',b,sc%estimators_(b)%estimator)
    end do
    if(.not.prefit)then
      do f=1,3
        do b=1,2
          call state('fold',2*(f-1)+b,sc%cv_estimators_(f,b)%estimator)
        end do
      end do
    end if
  case(3)
    if(weighted)then
      call sr%fit(x,y,bases,fr,w)
    else
      call sr%fit(x,y,bases,fr)
    end if
    call emit('transform',sr%transform(q));call emit('training',sr%training_meta_features_)
    call emit('prediction',reshape(sr%predict(q),[m,1]))
    do b=1,2
      call state('child',b,sr%estimators_(b)%estimator)
    end do
    if(.not.prefit)then
      do f=1,3
        do b=1,2
          call state('fold',2*(f-1)+b,sr%cv_estimators_(f,b)%estimator)
        end do
      end do
    end if
  end select
  do b=1,2
    call state('caller',b,bases(b)%estimator)
  end do
contains
  subroutine emit(name,value)
    character(*),intent(in)::name
    real(dp),intent(in)::value(:,:)
    integer::row
    print *,name,size(value,1),size(value,2)
    do row=1,size(value,1)
      print '(*(ES26.17E3,1X))',value(row,:)
    end do
  end subroutine
  subroutine state(prefix,b,model)
    character(*),intent(in)::prefix
    integer,intent(in)::b
    class(*),intent(in)::model
    character(50)::name
    integer::trees
    write(name,'(A,I0)')trim(prefix),b
    select type(model)
    type is(hist_gradient_boosting_classifier)
      trees=model%n_iter_
    type is(hist_gradient_boosting_regressor)
      trees=model%n_iter_
    type is(gradient_boosting_classifier)
      trees=model%n_estimators_
    type is(gradient_boosting_regressor)
      trees=model%n_estimators_
    class default
      error stop 'unknown state'
    end select
    call emit(trim(name),reshape([real(trees,dp)],[1,1]))
  end subroutine
end program
