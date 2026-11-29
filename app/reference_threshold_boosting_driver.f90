program reference_threshold_boosting_driver
  use sklearn_common,only:dp
  use sklearn_threshold,only:fixed_threshold_classifier,tuned_threshold_classifier_cv
  use sklearn_hist_gradient_boosting,only:hist_gradient_boosting_classifier
  use sklearn_classic_gradient_boosting,only:gradient_boosting_classifier
  use sklearn_classic_gradient_boosting,only:reset_boosting_fit
  use sklearn_sgd_clone,only:reset_sgd_fit
  use sklearn_base_dispatch,only:train_classifier,probabilities,decisions
  implicit none
  type(fixed_threshold_classifier)::fixed
  type(tuned_threshold_classifier_cv)::tuned
  type(hist_gradient_boosting_classifier)::hist
  type(gradient_boosting_classifier)::classic
  class(*),allocatable::base,child
  real(dp),allocatable::x(:,:),query(:,:),weight(:),score_weight(:),truth(:)
  integer,allocatable::y(:)
  integer::seed,family,mode,variant,method,orient,explicit,n,m,p,i,f
  character(40)::key
  read(*,*)seed,family,mode,variant,method,orient,explicit,n,m,p
  allocate(x(n,p),query(m,p),weight(n),score_weight(n),y(n),truth(m))
  do i=1,n
    read(*,*)x(i,:),y(i),weight(i),score_weight(i)
  end do
  do i=1,m
    read(*,*)query(i,:),truth(i)
  end do
  hist%max_iter=6;hist%max_depth=2;hist%min_samples_leaf=3;hist%max_bins=16;hist%random_state=seed+17
  hist%warm_start=.true.
  classic%n_estimators=6;classic%max_depth=2;classic%min_samples_leaf=3;classic%random_state=seed+17
  classic%warm_start=.true.
  if(variant==1)then
    hist%class_weight='balanced';hist%interaction_cst='pairwise';hist%monotonic_cst=[1,0,0,-1]
    classic%subsample=.8_dp;classic%loss='exponential'
  end if
  if(variant==2)hist%categorical_indices=[3]
  if(family==0)then
    call hist%fit(x,y,weight);hist%max_iter=3;allocate(base,source=hist)
  else
    call classic%fit(x,y,weight);classic%n_estimators=3;allocate(base,source=classic)
  end if
  fixed%response_method='auto'
  if(method==1)fixed%response_method='predict_proba'
  if(method==2)fixed%response_method='decision_function'
  tuned%response_method=fixed%response_method
  if(orient==0)then
    fixed%pos_label=-5
  else
    fixed%pos_label=9
  end if
  tuned%pos_label=fixed%pos_label
  if(mod(seed+variant,2)==0)then
    fixed%threshold=.4_dp;if(method==2)fixed%threshold=-.2_dp
  end if
  tuned%cv=3;tuned%random_state=seed;tuned%n_thresholds=13;tuned%store_cv_results=.true.
  tuned%scoring='balanced_accuracy';if(variant==1)tuned%scoring='f1'
  if(mode==1.or.mode==2)tuned%validation_fraction=.3_dp
  tuned%refit=mode/=2.and.mode/=3;tuned%prefit=mode==3;fixed%prefit=mode==3
  if(explicit==1)then
    if(method==2)then
      tuned%thresholds=[-3._dp,-.5_dp,0._dp,.5_dp,3._dp]
    else
      tuned%thresholds=[0._dp,.2_dp,.4_dp,.6_dp,.8_dp,1._dp]
    end if
  end if
  if(variant>0)then
    call fixed%fit(x,y,base,weight)
    call tuned%fit(x,y,base,weight,score_weight=score_weight)
  else
    call fixed%fit(x,y,base)
    call tuned%fit(x,y,base)
  end if
  call emit('fixed_prediction',real(reshape(fixed%predict(query),[m,1]),dp))
  call emit('tuned_prediction',real(reshape(tuned%predict(query),[m,1]),dp))
  call emit('fixed_proba',fixed%predict_proba(query));call emit('tuned_proba',tuned%predict_proba(query))
  call emit('fixed_decision',fixed%decision_function(query));call emit('tuned_decision',tuned%decision_function(query))
  call emit('score',reshape([fixed%score(query,nint(truth)),tuned%score(query,nint(truth))],[1,2]))
  call emit('classes',real(reshape(tuned%classes_,[1,2]),dp))
  call emit('best',reshape([tuned%best_threshold_,tuned%best_score_],[1,2]))
  call emit('grid',reshape(tuned%thresholds_,[1,size(tuned%thresholds_)]))
  call emit('scores',reshape(tuned%mean_test_score_,[1,size(tuned%mean_test_score_)]))
  call emit('fold_grids',tuned%fold_thresholds_);call emit('fold_scores',tuned%fold_scores_)
  do f=1,size(tuned%cv_splits_)
    write(key,'(A,I0)')'train',f
    call emit(key,real(reshape(tuned%cv_splits_(f)%train,[1,size(tuned%cv_splits_(f)%train)]),dp))
    write(key,'(A,I0)')'test',f
    call emit(key,real(reshape(tuned%cv_splits_(f)%test,[1,size(tuned%cv_splits_(f)%test)]),dp))
    allocate(child,source=base)
    if(mode/=3)then
      call reset_sgd_fit(child);call reset_boosting_fit(child)
      if(variant>0)then
        call train_classifier(child,x(tuned%cv_splits_(f)%train,:),y(tuned%cv_splits_(f)%train), &
          weight(tuned%cv_splits_(f)%train))
      else
        call train_classifier(child,x(tuned%cv_splits_(f)%train,:),y(tuned%cv_splits_(f)%train))
      end if
    end if
    write(key,'(A,I0)')'fold_proba',f
    call emit(key,probabilities(child,x(tuned%cv_splits_(f)%test,:)))
    write(key,'(A,I0)')'fold_decision',f
    call emit(key,decisions(child,x(tuned%cv_splits_(f)%test,:)))
    deallocate(child)
  end do
  call state('fixed_state',fixed%estimator_);call state('tuned_state',tuned%estimator_);call state('caller_state',base)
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
    integer::trees
    select type(model)
    type is(hist_gradient_boosting_classifier)
      trees=model%n_iter_
    type is(gradient_boosting_classifier)
      trees=model%n_estimators_
    end select
    call emit(name,reshape(real([trees,p],dp),[1,2]))
  end subroutine
end program
