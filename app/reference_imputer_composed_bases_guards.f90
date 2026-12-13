program reference_imputer_composed_bases_guards
 use sklearn,only:dp,ridge,pipeline,standard_scaler,transformed_target_regressor, &
 frozen_estimator,iterative_imputer,logistic_regression
 implicit none
 type(iterative_imputer)::model
 type(pipeline)::chain
 type(transformed_target_regressor)::target_reg
 type(frozen_estimator)::frozen
 type(ridge),target::reg
 type(logistic_regression)::classifier
 type(standard_scaler)::scale
 real(dp)::x(18,4),oldx(10,3),oldy(10)
 real(dp),allocatable::z(:,:)
 integer::i,j
 character(32)::mode
 call get_command_argument(1,mode)
 do j=1,4
 do i=1,18
 x(i,j)=sin(.17_dp*i*j)+.03_dp*j
 enddo
 enddo
 oldx=x(:10,:3);oldy=x(:10,2)
 do i=3,18,3;x(i,1)=-99;enddo
 model%missing_is_nan=.false.;model%missing_values=-99;model%max_iter=1
 model%sample_posterior=index(mode,'posterior')==1
 select case(trim(mode))
 case('posterior_target')
 allocate(target_reg%regressor,source=reg);allocate(model%base_estimator,source=target_reg)
 case('posterior_frozen_ridge','unfitted_frozen')
 if(mode=='posterior_frozen_ridge')call reg%fit(oldx,oldy)
 call frozen%set_params(reg);allocate(model%base_estimator,source=frozen)
 case default
 allocate(chain%steps(2));chain%steps(1)%name='scale';allocate(chain%steps(1)%model,source=scale)
 chain%steps(2)%name='reg'
 if(mode=='classifier')then
 allocate(chain%steps(2)%model,source=classifier)
 else
 allocate(chain%steps(2)%model,source=reg)
 endif
 allocate(model%base_estimator,source=chain)
 end select
 z=model%fit_transform(x);print *,'unexpected guard acceptance'
end program
