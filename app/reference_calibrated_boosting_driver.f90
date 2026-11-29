program reference_calibrated_boosting_driver
  use sklearn_common, only: dp
  use sklearn_calibrated_classifier, only: calibrated_classifier_cv
  use sklearn_hist_gradient_boosting, only: hist_gradient_boosting_classifier
  use sklearn_classic_gradient_boosting, only: gradient_boosting_classifier
  use sklearn_frozen, only: frozen_estimator
  implicit none
  type(hist_gradient_boosting_classifier), target :: hc
  type(gradient_boosting_classifier), target :: gc
  type(frozen_estimator) :: frozen
  type(calibrated_classifier_cv) :: model
  class(*), pointer :: base
  real(dp), allocatable :: x(:,:),train(:,:),q(:,:),w(:),tw(:),probability(:,:),response(:,:),parameters(:,:)
  integer, allocatable :: y(:),ty(:),qy(:),labels(:)
  integer :: seed,family,method,mode,variant,scenario,n,nt,p,m,i,j,k,f
  logical :: needs_fit
  character(40) :: name
  read(*,*) seed,family,method,mode,variant,scenario,n,nt,p,m
  allocate(x(n,p),train(nt,p),q(m,p),w(n),tw(nt),y(n),ty(nt),qy(m))
  do i=1,nt
    read(*,*) train(i,:),ty(i),tw(i)
  end do
  do i=1,n
    read(*,*) x(i,:),y(i),w(i)
  end do
  do i=1,m
    read(*,*) q(i,:),qy(i)
  end do
  hc%max_iter=4;hc%min_samples_leaf=3;hc%max_bins=16;hc%max_depth=2
  hc%learning_rate=.2_dp;hc%random_state=seed+11
  gc%n_estimators=4;gc%min_samples_leaf=3;gc%max_depth=2;gc%learning_rate=.2_dp;gc%random_state=seed+11
  if(variant>0) hc%categorical_indices=[3]
  if(variant==2) then
    hc%class_weight='balanced';hc%interaction_cst='pairwise';gc%subsample=.8_dp
    if(scenario==0) then
      hc%monotonic_cst=[1,0,0,-1];gc%loss='exponential'
    end if
  end if
  hc%warm_start=variant>0;gc%warm_start=variant>0
  needs_fit=variant>0.or.mode>=2
  if(needs_fit) then
    if(family==0) then
      hc%max_iter=8;call hc%fit(train,ty,tw);hc%max_iter=4
    else
      gc%n_estimators=8;call gc%fit(train,ty,tw);gc%n_estimators=4
    end if
  end if
  if(family==0) then
    base=>hc
  else
    base=>gc
  end if
  model%cv=3;model%ensemble=mode==0;model%prefit=mode==2.or.mode==4
  if(method==1) model%method='isotonic'
  if(mode>=3) then
    frozen%estimator=>base
    if(variant==1) then
      call model%fit(x,y,frozen,w)
    else
      call model%fit(x,y,frozen)
    end if
  else
    if(variant==1) then
      call model%fit(x,y,base,w)
    else
      call model%fit(x,y,base)
    end if
  end if
  probability=model%predict_proba(q);labels=model%predict(q)
  call emit('probability',probability);call emit('prediction',reshape(real(labels,dp),[m,1]))
  call emit('classes',reshape(real(model%classes_,dp),[1,size(model%classes_)]))
  call emit('score',reshape([model%score(q,qy)],[1,1]))
  call emit('pairs',reshape(real([size(model%calibrated_classifiers_)],dp),[1,1]))
  if(allocated(model%fold_id_)) then
    call emit('folds',reshape(real(model%fold_id_,dp),[1,n]))
  else
    call emit('folds',reshape([real(dp)::],[1,0]))
  end if
  do f=1,size(model%calibrated_classifiers_)
    write(name,'(a,i0)') 'pair_state_',f;call state(model%calibrated_classifiers_(f)%estimator_,trim(name))
    call scores(model%calibrated_classifiers_(f)%estimator_,q,response)
    write(name,'(a,i0)') 'query_response_',f;call emit(trim(name),response)
    k=size(model%calibrated_classifiers_(f)%calibrators_)
    if(method==0) then
      allocate(parameters(k,2))
      do j=1,k
        parameters(j,:)=[model%calibrated_classifiers_(f)%calibrators_(j)%a_, &
          model%calibrated_classifiers_(f)%calibrators_(j)%b_]
      end do
      write(name,'(a,i0)') 'parameters_',f;call emit(trim(name),parameters);deallocate(parameters)
    else
      do j=1,k
        write(name,'(a,i0,a,i0)') 'isotonic_x_',f,'_',j
        call emit(trim(name),reshape(model%calibrated_classifiers_(f)%calibrators_(j)%isotonic_model_%x_thresholds_, &
          [1,size(model%calibrated_classifiers_(f)%calibrators_(j)%isotonic_model_%x_thresholds_)]))
        write(name,'(a,i0,a,i0)') 'isotonic_y_',f,'_',j
        call emit(trim(name),reshape(model%calibrated_classifiers_(f)%calibrators_(j)%isotonic_model_%y_thresholds_, &
          [1,size(model%calibrated_classifiers_(f)%calibrators_(j)%isotonic_model_%y_thresholds_)]))
      end do
    end if
  end do
  call state(base,'caller_state')
  if(needs_fit) then
    call scores(base,q,response);call emit('caller_response',response)
  end if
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
  recursive subroutine state(estimator,key)
    class(*), intent(in) :: estimator
    character(*), intent(in) :: key
    class(*), pointer :: underlying
    select type(estimator)
    type is(frozen_estimator)
      underlying=>estimator%get_estimator();call state(underlying,key)
    type is(hist_gradient_boosting_classifier)
      call emit(key,reshape(real([estimator%n_iter_,estimator%n_features_in_],dp),[1,2]))
    type is(gradient_boosting_classifier)
      call emit(key,reshape(real([estimator%n_estimators_,estimator%n_features_in_],dp),[1,2]))
    end select
  end subroutine
  recursive subroutine scores(estimator,features,values)
    class(*), intent(in) :: estimator
    real(dp), intent(in) :: features(:,:)
    real(dp), allocatable, intent(out) :: values(:,:)
    class(*), pointer :: underlying
    integer :: classes
    select type(estimator)
    type is(frozen_estimator)
      underlying=>estimator%get_estimator();call scores(underlying,features,values);return
    type is(hist_gradient_boosting_classifier)
      values=estimator%decision_function(features);classes=size(estimator%classes_)
    type is(gradient_boosting_classifier)
      values=estimator%decision_function(features);classes=size(estimator%classes_)
    end select
    if(classes==1) values=-values
  end subroutine
end program
