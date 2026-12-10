program test_recursive_parameters
  use sklearn,only:dp,rfe,rfecv,ridge,logistic_regression,dummy_regressor,feature_string, &
    csr_matrix,csr_from_dense,csc_matrix,csc_from_csr
  use sklearn_common,only:require
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
  implicit none
  type(rfe)::model,copy
  type(rfecv)::cv
  type(ridge)::reg
  type(logistic_regression)::lr
  type(dummy_regressor)::dummy
  type(csr_matrix)::a,z
  type(csc_matrix)::c,inverse
  type(feature_string),allocatable::names(:)
  real(dp)::x(40,5),y(40),labels(40)
  real(dp),allocatable::dense(:,:),prediction(:)
  character(8)::input_names(5)=[character(8)::'alpha','beta','gamma','delta','epsilon']
  character(32)::mode
  integer,allocatable::ids(:)
  integer::i,j
  do i=1,40
    do j=1,5;x(i,j)=sin(i*j*.71_dp)+cos(i*(j+1)*.19_dp);enddo
  enddo
  y=3*x(:,2);labels=merge(9._dp,-4._dp,y>0)
  a=csr_from_dense(x);c=csc_from_csr(a)
  reg%alpha=.1_dp;reg%solver='lsqr';reg%tol=1.e-10_dp;reg%max_iter=1000
  lr%solver='lbfgs';lr%tol=1.e-10_dp;lr%max_iter=500
  call get_command_argument(1,mode)
  select case(trim(mode))
  case('fraction_zero');call model%set_n_features_to_select(0._dp);error stop 'zero fraction accepted'
  case('fraction_large');call model%set_n_features_to_select(1.01_dp);error stop 'fraction above one accepted'
  case('fraction_nan');call model%set_n_features_to_select(ieee_value(0._dp,ieee_quiet_nan));error stop 'NaN fraction accepted'
  case('direct_bad_fraction');model%use_fraction=.true.;model%feature_fraction=-1;call model%fit(x,y,reg);error stop 'invalid fraction fit accepted'
  case('bad_fit_names');call model%fit(x,y,reg,input_names(:4));error stop 'wrong names accepted'
  case('unfitted_names');names=model%get_feature_names_out();error stop 'unfitted names accepted'
  case('bad_query_names');call model%fit(x,y,reg);names=model%get_feature_names_out(input_names(:4));error stop 'wrong name count accepted'
  case('changed_names');call model%fit(a,y,reg,input_names);input_names(1)='changed';names=model%get_feature_names_out(input_names);error stop 'changed names accepted'
  case('tiny_ridge');call model%set_n_features_to_select(.01_dp);call model%fit(x,y,reg);error stop 'zero-feature Ridge fit accepted'
  case('empty_inverse')
    call model%set_n_features_to_select(.01_dp);model%importance_getter='callback';model%importance_function=>dummy_importance
    call model%fit(x,y,dummy);dense=model%transform(x);dense=model%inverse_transform(dense);error stop 'zero-column inverse accepted'
  end select
  call model%set_n_features_to_select(.4_dp)
  dense=model%fit_transform(x,y,reg,input_names)
  call require(model%n_features_==2.and.size(dense,2)==2,'fraction uses floor(p*fraction)')
  names=model%get_feature_names_out()
  call require(size(names)==2,'selected names count')
  ids=model%get_support_indices()
  do i=1,2
    call require(names(i)%text==trim(input_names(ids(i))),'selected names preserve input order')
  enddo
  copy=model;call model%set_n_features_to_select(1._dp);call model%fit(c,y,reg)
  call require(model%n_features_==5.and..not.allocated(model%feature_names_in_),'fraction one and unnamed refit clear names')
  names=model%get_feature_names_out();call require(names(1)%text=='x0'.and.names(5)%text=='x4','generated names are zero based')
  call require(allocated(copy%feature_names_in_).and.copy%n_features_==2,'deep copied name metadata')
  call model%set_n_features_to_select(1);call model%fit(c,labels,lr,input_names)
  names=model%get_feature_names_out(input_names);call require(size(names)==1,'real-label classifier retains names')
  call model%set_n_features_to_select(0);call model%fit(a,nint(y),reg,input_names)
  call require(model%n_features_==2.and.allocated(model%feature_names_in_),'integer regression forwards names and None adapter')
  cv%cv=4;cv%min_features_to_select=1;z=cv%fit_transform(a,y,reg,input_names)
  names=cv%get_feature_names_out();call require(size(names)==cv%n_features_.and.z%n_cols==size(names),'RFECV fitted names')
  call cv%fit(x,y,reg);call require(.not.allocated(cv%feature_names_in_),'RFECV refit clears names')
  model=rfe();call model%set_n_features_to_select(.01_dp)
  model%importance_getter='callback';model%importance_function=>dummy_importance
  call model%fit(c,y,dummy,input_names);z=model%transform(a);names=model%get_feature_names_out();prediction=model%predict(c)
  call require(model%n_features_==0.and.z%n_cols==0.and.size(names)==0,'tiny fraction may retain zero features')
  call require(maxval(abs(prediction-sum(y)/size(y)))<1.e-14_dp,'zero-feature dummy predictions')
  print *,'Recursive selection parameters: PASS'
contains
  subroutine dummy_importance(base,values)
    class(*),intent(in)::base
    real(dp),allocatable,intent(out)::values(:,:)
    integer::j
    select type(base)
    type is(dummy_regressor)
      values=reshape([(real(j,dp),j=1,base%n_features_in_)],[1,base%n_features_in_])
    class default;error stop 'unexpected dummy callback type'
    end select
  end subroutine
end program
