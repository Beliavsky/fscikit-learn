program test_sequential_forests
  use sklearn,only:dp,sequential_feature_selector,random_forest_regressor,random_forest_classifier, &
    extra_trees_regressor,extra_trees_classifier,csr_matrix,csr_from_dense,csc_matrix,csc_from_csr
  use sklearn_common,only:require
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
  implicit none
  type(sequential_feature_selector)::model
  type(random_forest_regressor)::reg
  type(random_forest_classifier)::clf
  type(extra_trees_regressor)::extra_reg
  type(extra_trees_classifier)::extra_clf
  type(csr_matrix)::a,zs
  type(csc_matrix)::c
  class(*),allocatable::base
  real(dp)::x(36,5),y(36,2),w(36),missing(36,5)
  real(dp),allocatable::z(:,:)
  integer::i,j,kind,classes(36,2)
  character(32)::mode
  do i=1,36
    do j=1,5;x(i,j)=sin(i*j*.71_dp)+cos(i*(j+1)*.19_dp);enddo
  enddo
  y(:,1)=3*x(:,2)-x(:,4);y(:,2)=-x(:,2)+4*x(:,4);classes=merge(1,0,y>0)
  w=[(.2_dp+mod(i,7)*.3_dp,i=1,36)];a=csr_from_dense(x);c=csc_from_csr(a)
  missing=x;missing(1:36:4,1)=ieee_value(0._dp,ieee_quiet_nan)
  reg%n_estimators=3;reg%random_state=7;reg%max_depth=4;call reg%set_max_features(1._dp)
  clf%n_estimators=3;clf%random_state=7;clf%max_depth=4;call clf%set_max_features(1._dp)
  extra_reg%n_estimators=3;extra_reg%random_state=7;extra_reg%max_depth=4;call extra_reg%set_max_features(1._dp)
  extra_clf%n_estimators=3;extra_clf%random_state=7;extra_clf%max_depth=4;call extra_clf%set_max_features(1._dp)
  model%n_features_to_select=2;model%cv=3
  call get_command_argument(1,mode)
  select case(trim(mode))
  case('absolute_nan');reg%criterion='absolute_error';call model%fit(missing,y(:,1),reg);error stop 'absolute forest accepted NaN'
  case('fit_weight');call model%fit(a,classes(:,1),clf,sample_weight=w(:35));error stop 'bad forest weights accepted'
  case('shape');call model%fit(x,classes(:35,1),clf);error stop 'bad forest response rows accepted'
  end select
  do kind=0,3
    select case(kind)
    case(0);allocate(base,source=reg)
    case(1);allocate(base,source=clf)
    case(2);allocate(base,source=extra_reg)
    case(3);allocate(base,source=extra_clf)
    end select
    if(mod(kind,2)==0)then
      z=model%fit_transform(x,y(:,1),base);zs=model%fit_transform(c,y,base,sample_weight=w,cv_sample_weight=w)
      call model%fit(missing,y(:,1),base)
    else
      z=model%fit_transform(x,classes(:,1),base);zs=model%fit_transform(a,classes,base,sample_weight=w,cv_sample_weight=w)
      call model%fit(missing,classes(:,1),base)
    endif
    call require(size(z,2)==2.and.zs%n_cols==2.and.count(model%support_)==2,'forest vector/matrix selector shape')
    select type(base)
    class is(random_forest_regressor);call require(.not.allocated(base%estimators_),'forest regressor caller remains unfitted')
    class is(random_forest_classifier);call require(.not.allocated(base%estimators_),'forest classifier caller remains unfitted')
    end select
    deallocate(base)
  enddo
  print *,'Sequential forest estimators: PASS'
end program
