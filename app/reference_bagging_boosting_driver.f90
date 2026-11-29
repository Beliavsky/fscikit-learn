program reference_bagging_boosting_driver
  use sklearn_common,only:dp
  use sklearn_bagging,only:bagging_classifier,bagging_regressor
  use sklearn_hist_gradient_boosting,only:hist_gradient_boosting_classifier,hist_gradient_boosting_regressor
  use sklearn_classic_gradient_boosting,only:gradient_boosting_classifier,gradient_boosting_regressor
  use sklearn_base_dispatch,only:probabilities,regression
  implicit none
  type(bagging_classifier)::bc
  type(bagging_regressor)::br
  type(hist_gradient_boosting_classifier)::hc
  type(hist_gradient_boosting_regressor)::hr
  type(gradient_boosting_classifier)::gc
  type(gradient_boosting_regressor)::gr
  class(*),allocatable::base
  real(dp),allocatable::x(:,:),q(:,:),y(:),w(:)
  integer::seed,mode,family,variant,k,n,m,d,i,b,stage,stages,count
  character(40)::prefix,name
  read(*,*)seed,mode,family,variant,k,n,m,d
  allocate(x(n,d),q(m,d),y(n),w(n))
  do i=1,n
    read(*,*)x(i,:),y(i),w(i)
  end do
  do i=1,m
    read(*,*)q(i,:)
  end do
  hc%max_iter=6;hc%max_depth=2;hc%min_samples_leaf=3;hc%max_bins=16;hc%warm_start=.true.
  hr%max_iter=6;hr%max_depth=2;hr%min_samples_leaf=3;hr%max_bins=16;hr%warm_start=.true.
  gc%n_estimators=6;gc%max_depth=2;gc%min_samples_leaf=3;gc%warm_start=.true.
  gr%n_estimators=6;gr%max_depth=2;gr%min_samples_leaf=3;gr%warm_start=.true.
  if(variant==7)then
    hc%categorical_indices=[3];hr%categorical_indices=[3]
  end if
  if(mode==0)then
    if(family==0)then
      call hc%fit(x,nint(y),w);hc%max_iter=3;allocate(base,source=hc)
    else
      call gc%fit(x,nint(y),w);gc%n_estimators=3;allocate(base,source=gc)
    end if
  else
    if(family==0)then
      call hr%fit(x,y,w);hr%max_iter=3;allocate(base,source=hr)
    else
      call gr%fit(x,y,w);gr%n_estimators=3;allocate(base,source=gr)
    end if
  end if
  bc%n_estimators=5;bc%random_state=seed;br%n_estimators=5;br%random_state=seed
  select case(variant)
  case(1)
    bc%max_samples=30;bc%max_features=3;br%max_samples=30;br%max_features=3
  case(2)
    bc%bootstrap=.false.;bc%max_samples=30;bc%max_features=2
    br%bootstrap=.false.;br%max_samples=30;br%max_features=2
  case(3)
    bc%bootstrap_features=.true.;bc%max_features=3;br%bootstrap_features=.true.;br%max_features=3
  case(4)
    bc%n_estimators=12;bc%oob_score=.true.;bc%max_samples_fraction=.6_dp
    br%n_estimators=12;br%oob_score=.true.;br%max_samples_fraction=.6_dp
  case(5)
    bc%n_estimators=2;bc%warm_start=.true.;bc%max_samples_fraction=.7_dp;bc%max_features=3
    br%n_estimators=2;br%warm_start=.true.;br%max_samples_fraction=.7_dp;br%max_features=3
  end select
  stages=1;if(variant==5)stages=2
  do stage=1,stages
    write(prefix,'(A,I0,A)')'s',stage,'_'
    if(stage==2)then
      bc%n_estimators=5;br%n_estimators=5
    end if
    if(mode==0)then
      if(mod(variant,2)==1)then
        call bc%fit(x,nint(y),base,w)
      else
        call bc%fit(x,nint(y),base)
      end if
      call emit(trim(prefix)//'prediction',real(reshape(bc%predict(q),[m,1]),dp))
      call emit(trim(prefix)//'probability',bc%predict_proba(q))
      call emit(trim(prefix)//'classes',real(reshape(bc%classes_,[1,k]),dp))
      if(variant==4)then
        call emit(trim(prefix)//'oob',bc%oob_decision_function_)
        call emit(trim(prefix)//'oob_score',reshape([bc%oob_score_],[1,1]))
      end if
      do b=1,bc%n_estimators_
        write(name,'(A,A,I0)')trim(prefix),'features',b
        call emit(name,real(reshape(bc%estimators_features_(b)%values,[1,bc%max_features_]),dp))
        write(name,'(A,A,I0)')trim(prefix),'samples',b
        call emit(name,real(reshape(bc%estimators_samples_(b)%values,[1,bc%max_samples_]),dp))
        write(name,'(A,A,I0)')trim(prefix),'state',b
        call state(name,bc%estimators_(b)%estimator)
        write(name,'(A,A,I0)')trim(prefix),'response',b
        call emit(name,probabilities(bc%estimators_(b)%estimator,q(:,bc%estimators_features_(b)%values)))
      end do
    else
      if(mod(variant,2)==1)then
        call br%fit(x,y,base,w)
      else
        call br%fit(x,y,base)
      end if
      call emit(trim(prefix)//'prediction',reshape(br%predict(q),[m,1]))
      if(variant==4)then
        call emit(trim(prefix)//'oob',reshape(br%oob_prediction_,[n,1]))
        call emit(trim(prefix)//'oob_score',reshape([br%oob_score_],[1,1]))
      end if
      do b=1,br%n_estimators_
        write(name,'(A,A,I0)')trim(prefix),'features',b
        call emit(name,real(reshape(br%estimators_features_(b)%values,[1,br%max_features_]),dp))
        write(name,'(A,A,I0)')trim(prefix),'samples',b
        call emit(name,real(reshape(br%estimators_samples_(b)%values,[1,br%max_samples_]),dp))
        write(name,'(A,A,I0)')trim(prefix),'state',b
        call state(name,br%estimators_(b)%estimator)
        write(name,'(A,A,I0)')trim(prefix),'response',b
        call emit(name,reshape(regression(br%estimators_(b)%estimator,q(:,br%estimators_features_(b)%values)),[m,1]))
      end do
    end if
  end do
  call state('caller',base)
contains
  subroutine emit(name,value)
    character(*),intent(in)::name
    real(dp),intent(in)::value(:,:)
    integer::row
    print *,trim(name),size(value,1),size(value,2)
    do row=1,size(value,1)
      print '(*(ES26.17E3,1X))',value(row,:)
    end do
  end subroutine
  subroutine state(name,model)
    character(*),intent(in)::name
    class(*),intent(in)::model
    integer::trees,seed
    select type(model)
    type is(hist_gradient_boosting_classifier)
      trees=model%n_iter_;seed=model%random_state
    type is(hist_gradient_boosting_regressor)
      trees=model%n_iter_;seed=model%random_state
    type is(gradient_boosting_classifier)
      trees=model%n_estimators_;seed=model%random_state
    type is(gradient_boosting_regressor)
      trees=model%n_estimators_;seed=model%random_state
    end select
    call emit(name,reshape(real([trees,seed],dp),[1,2]))
  end subroutine
end program
