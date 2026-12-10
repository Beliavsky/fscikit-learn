program test_recursive_configured
  use sklearn,only:dp,rfe,rfecv,ridge,logistic_regression,feature_string, &
    csr_matrix,csr_from_dense,csc_matrix,csc_from_csr
  use sklearn_common,only:require
  use sklearn_recursive_selection,only:reset_recursive_fit
  implicit none
  type(rfe)::model,copy,missing
  type(rfecv)::cv
  type(ridge)::reg
  type(logistic_regression)::lr
  type(csr_matrix)::a,z
  type(csc_matrix)::c
  type(feature_string),allocatable::names(:)
  real(dp)::x(48,5),y(48),real_labels(48)
  real(dp),allocatable::prediction(:),saved(:),weights(:,:),dense(:,:)
  integer::i,j,labels(48)
  character(32)::mode
  character(8)::input_names(5)=[character(8)::'alpha','beta','gamma','delta','epsilon']
  do i=1,48
    do j=1,5;x(i,j)=sin(i*j*.71_dp)+cos(i*(j+1)*.19_dp);enddo
  enddo
  y=3*x(:,2)-1.5*x(:,4);labels=merge(9,-4,y>0);real_labels=real(labels,dp)
  a=csr_from_dense(x);c=csc_from_csr(a)
  reg%alpha=.5_dp;reg%solver='lsqr';reg%tol=1.e-10_dp;reg%max_iter=1000
  lr%solver='lbfgs';lr%tol=1.e-10_dp;lr%max_iter=500
  call get_command_argument(1,mode)
  select case(trim(mode))
  case('missing_dense_real');call missing%fit(x,y);error stop 'missing configured estimator accepted'
  case('missing_dense_integer');call missing%fit(x,labels);error stop 'missing configured estimator accepted'
  case('missing_csr_real');call missing%fit(a,y);error stop 'missing configured estimator accepted'
  case('missing_csr_integer');call missing%fit(a,labels);error stop 'missing configured estimator accepted'
  case('missing_csc_real');call missing%fit(c,y);error stop 'missing configured estimator accepted'
  case('missing_csc_integer');call missing%fit(c,labels);error stop 'missing configured estimator accepted'
  case('missing_cv');call cv%fit(a,y);error stop 'missing RFECV configured estimator accepted'
  case('unsupported_constructor');allocate(missing%estimator,source=1);call missing%fit(x,y);error stop 'unsupported base accepted'
  end select
  model=rfe();allocate(model%estimator,source=reg)
  call model%set_n_features_to_select(.4_dp)
  dense=model%fit_transform(x,y,feature_names=input_names)
  call require(model%n_features_==2.and.size(dense,2)==2,'configured dense fitting')
  names=model%get_feature_names_out();call require(size(names)==2,'configured fit retains feature names')
  select type(base=>model%estimator)
  type is(ridge)
    call require(.not.allocated(base%coef_).and.base%alpha==.5_dp,'constructor prototype stays unchanged')
  class default;error stop 'constructor dynamic type changed'
  end select
  saved=model%predict(x);copy=model
  select type(base=>copy%estimator_)
  type is(ridge);base%coef_=0
  end select
  call require(all(model%predict(x)==saved),'generic fitted state is deeply copied')
  select type(base=>copy%estimator)
  type is(ridge);base%alpha=100
  end select
  select type(base=>model%estimator)
  type is(ridge);call require(base%alpha==.5_dp,'configured prototypes are deeply copied')
  end select
  z=model%fit_transform(a,nint(y));call require(z%n_cols==2,'configured integer regression targets')
  call lr%fit(x,labels);lr%warm_start=.true.;weights=lr%coef_
  call model%fit(c,real_labels,lr,input_names)
  call require(model%is_classifier_.and.model%score(c,labels)>.9_dp,'one-fit classifier override')
  call require(all(lr%coef_==weights),'fitted override caller remains unchanged')
  select type(base=>model%estimator)
  type is(ridge)
  class default;error stop 'override replaced configured constructor'
  end select
  call model%fit(c,y);call require(.not.model%is_classifier_,'next fit returns to configured constructor')
  model=rfe();allocate(model%estimator,source=lr);call model%set_n_features_to_select(2)
  call model%fit(a,labels)
  select type(base=>model%estimator)
  type is(logistic_regression);call require(all(base%coef_==weights),'configured fitted warm-start prototype is preserved')
  end select
  call reset_recursive_fit(model)
  call require(allocated(model%estimator).and..not.allocated(model%estimator_).and..not.allocated(model%support_), &
    'reset preserves constructor and clears learned state')
  call require(model%n_features_==0.and.model%n_features_in_==0.and..not.allocated(model%feature_names_in_),'reset metadata')
  call model%fit(x,real_labels);call require(model%is_classifier_,'configured model refits after reset')
  cv=rfecv();allocate(cv%estimator,source=reg);cv%cv=4
  z=cv%fit_transform(a,y,feature_names=input_names);call require(z%n_cols==cv%n_features_,'configured RFECV fit_transform')
  copy=cv%rfe;call require(allocated(copy%estimator_),'parent assignment retains generic fitted estimator')
  call reset_recursive_fit(cv)
  call require(allocated(cv%estimator).and..not.allocated(cv%cv_results_%n_features),'RFECV reset clears results')
  call cv%fit(c,y);call require(cv%n_features_>=1,'configured RFECV refits')
  allocate(missing%estimator,source=1);call missing%fit(x,y,reg)
  call require(allocated(missing%estimator_),'explicit override takes precedence over unsupported constructor')
  print *,'Configured recursive selection: PASS'
end program
