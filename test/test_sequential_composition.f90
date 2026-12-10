program test_sequential_composition
  use sklearn,only:dp,sequential_feature_selector,linear_regression,ridge,logistic_regression,pipeline, &
    grid_search_cv,parameter_set,param,composition_matrix,feature_string,csr_matrix,csr_from_dense,csc_matrix,csc_from_csr
  use sklearn_common,only:require
  use sklearn_search_adapters,only:set_search_params,reset_search_clone
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
  implicit none
  type(sequential_feature_selector)::selector,classification,missing
  type(linear_regression)::ols
  type(ridge)::inner,tail
  type(logistic_regression)::lr
  type(pipeline)::chain,only_selector,prefix,nested,cls,copy
  type(grid_search_cv)::search,standalone
  type(parameter_set)::params
  type(composition_matrix)::mixed,restored
  type(csr_matrix)::a
  type(csc_matrix)::c
  type(feature_string),allocatable::names(:)
  real(dp)::x(48,5),y(48),nonfinite(48)
  real(dp),allocatable::z(:,:),prediction(:),inverse(:,:),prob(:,:),margins(:,:)
  integer::i,labels(48)
  character(32)::mode
  do i=1,48
    x(i,:)=[sin(real(i,dp)),cos(real(i*2,dp)),sin(real(i*3,dp)),cos(real(i*4,dp)),sin(real(i*5,dp))]
  enddo
  y=3*x(:,2)-2*x(:,4);labels=merge(1,0,x(:,2)>0)
  a=csr_from_dense(x);c=csc_from_csr(a)
  inner%alpha=.01_dp;inner%solver='lsqr';inner%tol=1.e-10_dp;inner%max_iter=1000
  selector%n_features_to_select=2;selector%cv=3;allocate(selector%estimator,source=inner)
  lr%solver='lbfgs';lr%tol=1.e-10_dp;lr%max_iter=500
  classification%n_features_to_select=1;classification%cv=3;allocate(classification%estimator,source=lr)
  call get_command_argument(1,mode)
  select case(trim(mode))
  case('missing_base');call missing%fit(x,y);error stop 'missing configured base accepted'
  case('real_nonintegral');call classification%fit(x,y);error stop 'nonintegral classification target accepted'
  case('nan_no_fit_integer')
    nonfinite=ieee_value(0._dp,ieee_quiet_nan)
    call classification%set_n_features_to_select(1._dp);classification%direction='backward';classification%cv=100
    call classification%fit(x,nonfinite);error stop 'integer CV accepted NaN class target'
  case('search_count_zero','search_fraction_invalid','search_direction_long','search_unknown_scorer')
    allocate(params%items(1))
    select case(trim(mode))
    case('search_count_zero');params%items(1)%name='n_features_to_select';params%items(1)%value=param(0)
    case('search_fraction_invalid');params%items(1)%name='n_features_to_select';params%items(1)%value=param(1.1_dp)
    case('search_direction_long');params%items(1)%name='direction';params%items(1)%value=param('backward_extra')
    case('search_unknown_scorer');params%items(1)%name='scoring';params%items(1)%value=param('not_a_scorer')
    end select
    call set_search_params(selector,params);error stop 'invalid selector parameter accepted'
  end select
  call selector%fit(c,y)
  call require(all(selector%get_support_indices()==[2,4]),'configured CSC selector base')
  select type(base=>selector%estimator)
  type is(ridge);call require(.not.allocated(base%coef_),'configured caller base stays unfitted')
  end select
  call classification%fit(a,real(labels,dp))
  call require(all(classification%get_support_indices()==[2]),'real integral classifier targets follow base tags')
  allocate(only_selector%steps(1));only_selector%steps(1)%name='select'
  allocate(only_selector%steps(1)%model,source=selector)
  z=only_selector%fit_transform(x,y)
  call require(all(z==x(:,[2,4])).and.only_selector%can_transform().and.only_selector%can_inverse(), &
    'final selector fits and transforms through Pipeline')
  names=only_selector%get_feature_names_out()
  call require(names(1)%text=='x1'.and.names(2)%text=='x3','Pipeline selected names')
  inverse=only_selector%inverse_transform(z)
  call require(all(inverse(:,[2,4])==z).and.count(inverse(:,[1,3,5])/=0)==0,'Pipeline dense selection inverse')
  mixed=only_selector%fit_transform_mixed(a,y)
  call require(mixed%is_sparse().and.mixed%n_cols()==2,'Pipeline sparse selector transform')
  restored=only_selector%inverse_transform_mixed(mixed%sparse)
  call require(restored%is_sparse().and.restored%source_format()==2,'Pipeline sparse inverse retains CSC format')
  call require(all(restored%to_dense()==inverse),'Pipeline sparse inverse values')
  allocate(chain%steps(2));chain%steps(1)%name='select';chain%steps(2)%name='tail'
  allocate(chain%steps(1)%model,source=selector);allocate(chain%steps(2)%model,source=ols)
  call chain%fit(a,y);prediction=chain%predict(x)
  call require(maxval(abs(prediction-y))<1.e-8_dp,'sparse selector/regressor pipeline')
  prefix=chain%slice(1,1);names=prefix%get_feature_names_out()
  call require(size(names)==2,'sliced selector pipeline feature names')
  allocate(nested%steps(2));nested%steps(1)%name='inner';nested%steps(2)%name='tail'
  allocate(nested%steps(1)%model,source=only_selector);allocate(nested%steps(2)%model,source=ols)
  call nested%fit(x,y);call require(maxval(abs(nested%predict(x)-y))<1.e-8_dp,'nested selector pipeline')
  allocate(cls%steps(2));cls%steps(1)%name='select';cls%steps(2)%name='tail'
  allocate(cls%steps(1)%model,source=classification);allocate(cls%steps(2)%model,source=lr)
  call cls%fit(a,real(labels,dp));prob=cls%predict_proba(a);margins=cls%decision_function(x)
  call require(all(cls%predict_class(x)==labels),'configured classifier selector in Pipeline')
  call require(maxval(abs(prob(:,2)-1/(1+exp(-margins(:,1)))))<1.e-12_dp,'Pipeline classifier probability/margin')
  copy=cls;call reset_search_clone(cls)
  select type(model=>cls%steps(1)%model)
  type is(sequential_feature_selector)
    call require(.not.allocated(model%support_).and.allocated(model%estimator),'selector clone clears fitted mask and keeps configuration')
  end select
  call require(all(copy%predict_class(x)==labels),'copied pipeline retains fitted selector')
  allocate(params%items(2));params%items(1)%name='select__n_features_to_select';params%items(1)%value=param(.5_dp)
  params%items(2)%name='select__estimator__alpha';params%items(2)%value=param(.7_dp)
  call set_search_params(chain,params)
  select type(model=>chain%steps(1)%model)
  type is(sequential_feature_selector)
    call require(model%use_fraction.and.model%feature_fraction==.5_dp,'nested fractional selector parameter')
    select type(base=>model%estimator)
    type is(ridge);call require(base%alpha==.7_dp,'nested selector estimator parameter')
    end select
  end select
  allocate(search%estimator,source=chain);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(2))
  search%param_grid(1)%axes(1)%name='select__n_features_to_select'
  search%param_grid(1)%axes(1)%values=[param(1),param(2)]
  search%param_grid(1)%axes(2)%name='select__estimator__alpha'
  search%param_grid(1)%axes(2)%values=[param(.01_dp),param(.7_dp)]
  search%cv=3;search%scoring='r2';call search%fit(x,y)
  call require(size(search%cv_results_%params)==4.and.search%best_index_>0,'nested selector grid search')
  call require(maxval(abs(search%predict(x)-y))<1.e-8_dp,'grid-search selector refit prediction')
  allocate(standalone%estimator,source=selector);standalone%param_grid=search%param_grid
  standalone%param_grid(1)%axes(1)%name='n_features_to_select'
  standalone%param_grid(1)%axes(2)%name='estimator__alpha'
  standalone%scorer_func=>selected_width;standalone%cv=3
  call standalone%fit(x,y);z=standalone%transform(x);inverse=standalone%inverse_transform(z)
  call require(size(z,2)==2.and.size(inverse,2)==5,'standalone selector search transform and inverse')
  call classification%set_n_features_to_select(1._dp);classification%direction='backward';classification%cv=100
  call classification%fit(x,y)
  call require(all(classification%support_),'no-fit classifier accepts continuous target without materializing folds')
  allocate(classification%cv_splits(1));classification%cv_splits(1)%train=[1,2];classification%cv_splits(1)%test=[3,4]
  nonfinite=ieee_value(0._dp,ieee_quiet_nan);call classification%fit(x,nonfinite)
  call require(all(classification%support_),'explicit CV no-fit branch does not inspect class target finiteness')
  params=parameter_set();allocate(params%items(4))
  params%items(1)%name='n_features_to_select';params%items(1)%value=param('auto')
  params%items(2)%name='tol';params%items(2)%value=param()
  params%items(3)%name='scoring';params%items(3)%value=param()
  params%items(4)%name='cv';params%items(4)%value=param()
  selector%tol=ieee_value(0._dp,ieee_quiet_nan);selector%use_tol=.true.
  allocate(selector%cv_splits(1));selector%cv_splits(1)%train=[1,2];selector%cv_splits(1)%test=[3,4]
  call set_search_params(selector,params)
  call require(.not.selector%use_tol.and.selector%tol==0.and.selector%cv==5.and..not.allocated(selector%cv_splits), &
    'None-valued selector search parameters restore defaults')
  call require(selector%n_features_to_select==0.and..not.selector%use_fraction.and.selector%scoring=='auto', &
    'auto feature count and default scoring parameter adaptation')
  print *,'SequentialFeatureSelector composition: PASS'
contains
  real(dp)function selected_width(model,x,yr,yi)result(value)
    class(*),intent(in)::model
    real(dp),intent(in)::x(:,:)
    real(dp),optional,intent(in)::yr(:)
    integer,optional,intent(in)::yi(:)
    value=0
    select type(model)
    type is(sequential_feature_selector);value=real(count(model%get_support()),dp)
    end select
  end function
end program
