program test_dummy_search
 use sklearn_common,only:dp,require
 use sklearn_dummy,only:dummy_classifier,dummy_regressor
 use sklearn_parameter_space,only:parameter_set,param
 use sklearn_search_adapters,only:set_search_params,reset_search_clone
 use sklearn_matrix_models,only:matrix_model_set_params
 use sklearn_feature_composition,only:clone_model
 use sklearn_sparse,only:csr_from_dense
 implicit none
 type(dummy_classifier)::c
 type(dummy_regressor)::r
 type(parameter_set)::params
 class(*),allocatable::fresh
 real(dp)::x(18,2),y(18,2)
 integer::yi(18,2),i
 real(dp),allocatable::pred(:,:)
 integer,allocatable::labels(:,:)
 character(40)::mode
 call get_command_argument(1,mode)
 do i=1,18
  x(i,:)=[real(i,dp),sin(real(i,dp))];yi(i,:)=[mod(i,2),1-mod(i,2)];y(i,:)=x(i,:)
 end do
 allocate(params%items(1));params%items(1)%name='constant';params%items(1)%value=param([0,1])
 call matrix_model_set_params(c,params);c%strategy='constant'
 call c%fit(csr_from_dense(x),yi);labels=c%predict_multi(x)
 call require(all(labels(:,1)==0).and.all(labels(:,2)==1),'matrix class constants through shared typed setter')
 call clone_model(c,fresh)
 select type(m=>fresh)
 type is(dummy_classifier)
  call require(.not.allocated(m%distributions_).and..not.allocated(m%classes_).and..not.allocated(m%class_prior_), &
   'classifier clone clears all fitted distributions')
  call require(m%n_classes_==0.and.m%n_outputs_==0.and..not.m%sparse_output_,'classifier clone clears output metadata')
  call require(all(m%constant_values==[0,1]),'classifier clone preserves constant array')
  if(mode=='unfitted_class')labels=m%predict_multi(x)
 end select
 deallocate(fresh)
 params%items(1)%value=param(1);call set_search_params(c,params)
 call require(.not.allocated(c%constant_values),'scalar constant replaces array')
 call c%fit(x,yi(:,1));call require(all(c%predict(x)==1),'scalar class constant after array fit')
 params%items(1)%value=param([real(-huge(1),dp)-1,1._dp]);call set_search_params(c,params)
 yi(:,1)=-huge(1)-1;call c%fit(x,yi);labels=c%predict_multi(x)
 call require(all(labels(:,1)==-huge(1)-1).and.all(labels(:,2)==1),'minimum native integer class constant round trip')
 do i=1,18
  yi(i,1)=mod(i,2)
 end do
 params%items(1)%value=param();call set_search_params(c,params)
 if(mode=='none_class')call c%fit(x,yi(:,1))
 if(mode=='none_class_sparse')call c%fit(csr_from_dense(x),csr_from_dense(real(yi,dp)))
 call clone_model(c,fresh)
 select type(m=>fresh)
 type is(dummy_classifier)
  call require(m%constant_is_none,'classifier clone preserves explicit None')
 end select
 deallocate(fresh)
 params%items(1)%value=param([.4_dp,1.2_dp]);call matrix_model_set_params(r,params);r%strategy='constant'
 call r%fit(x,y);call reset_search_clone(r)
 call require(.not.r%fitted_.and..not.allocated(r%constants_),'regressor reset clears learned state')
 call require(all(r%constant_values==[.4_dp,1.2_dp]),'regressor reset preserves array constructor')
 if(mode=='unfitted_reg')pred=r%predict_multi(x)
 call r%fit(csr_from_dense(x),y);pred=r%predict_multi(x)
 call require(all(pred(:,1)==.4_dp).and.all(pred(:,2)==1.2_dp),'regression constant array after sparse refit')
 params%items(1)%value=param();call set_search_params(r,params)
 if(mode=='none_reg')call r%fit(x,y)
 r%strategy='mean';call r%fit(x,y)
 call require(r%fitted_,'None constant is ignored by mean strategy')
 params%items(1)%name='quantile';call set_search_params(r,params)
 call r%fit(x,y);r%strategy='quantile'
 if(mode=='none_quantile')call r%fit(x,y)
 params%items(1)%value=param(.37_dp);call set_search_params(r,params)
 call r%fit(x,y);call require(r%fitted_,'numeric quantile replaces explicit None')
 print *,'Dummy constructor arrays, None states, clone cleanup and sparse refits PASS'
end program
