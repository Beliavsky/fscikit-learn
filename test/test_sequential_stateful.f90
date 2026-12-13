program test_sequential_stateful
 use sklearn_common,only:dp,require
 use sklearn_sequential_selection,only:sequential_feature_selector
 use sklearn_pipeline,only:pipeline
 use sklearn_iterative_impute,only:iterative_imputer
 use sklearn_density,only:kernel_density
 use sklearn_linear_model,only:ridge
 implicit none
 type(sequential_feature_selector)::outer,inner
 type(pipeline)::base
 type(iterative_imputer)::imputer
 type(kernel_density)::density
 type(ridge)::reg
 real(dp)::x(24,4),y(24)
 integer::i,j
 character(32)::mode
 logical,allocatable::mask(:)
 do i=1,24
  do j=1,4
   x(i,j)=sin(i*j*.71_dp)+cos(i*(j+1)*.19_dp)
  end do
 end do
 y=3*x(:,2)-x(:,4)
 call get_command_argument(1,mode)
 outer%n_features_to_select=2;outer%cv=2
 allocate(base%steps(2));base%steps(1)%name='prefix';base%steps(2)%name='tail'
 if(trim(mode)=='nested')then
  inner%n_features_to_select=1;inner%cv=2;reg%alpha=.5_dp;reg%solver='lsqr';reg%tol=1.e-12_dp
  allocate(inner%estimator,source=reg)
  allocate(base%steps(1)%model,source=inner);allocate(base%steps(2)%model,source=reg)
  outer%direction='backward';allocate(outer%estimator,source=base)
  call outer%fit(x,y)
 else
  do i=1,24
   if(mod(i,4)==0)x(i,1)=-99
   if(mod(i,5)==0)x(i,3)=-99
  end do
  imputer%missing_is_nan=.false.;imputer%missing_values=-99;imputer%max_iter=2;imputer%tol=0
  imputer%sample_posterior=.true.;imputer%random_state=42;density%bandwidth=.7_dp
  allocate(base%steps(1)%model,source=imputer);allocate(base%steps(2)%model,source=density)
  allocate(outer%estimator,source=base);call outer%fit(x)
 endif
 mask=outer%get_support();call require(count(mask)==2,'stateful sequential selector returns two features')
 select type(prototype=>outer%estimator)
 type is(pipeline);call require(prototype%n_features_in_==0,'selection leaves its configured base unfitted')
 end select
 print *,'target-free mutable scoring and recursive selector composition passed'
end program
