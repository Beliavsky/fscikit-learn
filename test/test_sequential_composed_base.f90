program test_sequential_composed_base
 use sklearn_common,only:dp,require
 use sklearn_sequential_selection,only:sequential_feature_selector
 use sklearn_pipeline,only:pipeline
 use sklearn_iterative_impute,only:iterative_imputer
 use sklearn_linear_model,only:ridge
 implicit none
 type(sequential_feature_selector)::selector
 type(pipeline)::base
 type(iterative_imputer)::imputer
 type(ridge)::reg
 real(dp)::x(24,4),y(24),ym(24,2)
 real(dp),allocatable::z(:,:)
 logical,allocatable::mask(:)
 integer::i,j
 do i=1,24
  do j=1,4
   x(i,j)=sin(.17_dp*i*j)+.03_dp*j
  end do
  y(i)=3+x(i,1)-.7_dp*x(i,2)+x(i,3)
  ym(i,:)=[y(i),2+x(i,2)+.2_dp*x(i,4)]
  if(mod(i,3)==0)x(i,1)=-99
  if(mod(i,4)==0)x(i,3)=-99
 end do
 imputer%missing_is_nan=.false.;imputer%missing_values=-99;imputer%max_iter=2;imputer%tol=0
 imputer%sample_posterior=.true.;imputer%random_state=42
 reg%alpha=.5_dp;reg%solver='lsqr';reg%tol=1.e-12_dp
 allocate(base%steps(2));base%steps(1)%name='impute';base%steps(2)%name='reg'
 allocate(base%steps(1)%model,source=imputer);allocate(base%steps(2)%model,source=reg)
 selector%cv=3;selector%n_features_to_select=2;allocate(selector%estimator,source=base)
 call selector%fit(x,y);mask=selector%get_support();z=selector%transform(x)
 call require(count(mask)==2.and.size(z,2)==2,'composed SFS returns the selected columns')
 select type(prototype=>selector%estimator)
 type is(pipeline)
  call require(prototype%n_features_in_==0,'SFS must not fit its configured Pipeline prototype')
 end select
 selector%scoring='neg_mean_squared_error';selector%direction='backward'
 call selector%fit(x,ym);mask=selector%get_support()
 call require(count(mask)==2,'composed SFS supports matrix regression targets')
 print *,'composed sequential selection and prototype isolation passed'
end program
