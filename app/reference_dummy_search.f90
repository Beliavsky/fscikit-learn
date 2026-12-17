program reference_dummy_search
 use sklearn_common,only:dp
 use sklearn_dummy,only:dummy_classifier,dummy_regressor
 use sklearn_pipeline,only:pipeline
 use sklearn_function_transformer,only:function_transformer
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_parameter_space,only:parameter_set,param
 use sklearn_search_adapters,only:fit_search_native,set_search_params
 use sklearn_matrix_models,only:matrix_model_fit,matrix_model_predict,matrix_model_score,matrix_model_response,matrix_prediction
 use sklearn_search,only:grid_search_cv
 implicit none
 class(*),allocatable::base,model
 type(pipeline)::chain
 type(function_transformer)::sparsify
 type(parameter_set)::params
 type(grid_search_cv)::search
 type(matrix_prediction)::response
 real(dp),allocatable::x(:,:),y(:,:),q(:,:),yq(:,:),w(:),pred(:,:),vec(:)
 integer::u,v,n,p,nq,nout,family,setting,workflow,weighted,prefit,seed,i,j,leaf
 character(512)::file
 character(40)::prefix
 character(16),parameter::cstrategies(5)=[character(16)::'prior','most_frequent','stratified','uniform','constant']
 character(16),parameter::rstrategies(4)=[character(16)::'mean','median','quantile','constant']
 call get_command_argument(1,file);open(newunit=u,file=trim(file),status='old')
 call get_command_argument(2,file);open(newunit=v,file=trim(file),status='replace')
 read(u,*)n,p,nq,nout,family,setting,workflow,weighted,prefit,seed
 allocate(x(n,p),y(n,nout),q(nq,p),yq(nq,nout))
 do i=1,n
  read(u,*)x(i,:),y(i,:)
 end do
 do i=1,nq
  read(u,*)q(i,:),yq(i,:)
 end do
 if(weighted==1)then
  allocate(w(n));read(u,*)w
 end if
 close(u)
 if(family==1)then
  allocate(dummy_classifier::base)
 else
  allocate(dummy_regressor::base)
 end if
 if(prefit==1)call matrix_model_fit(base,x(:12,:),y(:12,:))
 prefix=''
 if(workflow==0)then
  allocate(model,source=base)
 else
  leaf=1
  if(workflow>=2)leaf=2
  allocate(chain%steps(leaf))
  if(workflow>=2)then
   sparsify%func_dense_to_csr=>to_csr;sparsify%accept_sparse=.true.
   chain%steps(1)%name='csr';allocate(chain%steps(1)%model,source=sparsify)
  end if
  chain%steps(leaf)%name='dummy';allocate(chain%steps(leaf)%model,source=base);prefix='dummy__'
  if(workflow==3)then
   allocate(pipeline::model)
   select type(m=>model)
   type is(pipeline)
    allocate(m%steps(1));m%steps(1)%name='inner';allocate(m%steps(1)%model,source=chain)
   end select
   prefix='inner__dummy__'
  else
   allocate(model,source=chain)
  end if
 end if
 allocate(params%items(3))
 params%items(1)%name=trim(prefix)//'strategy'
 params%items(2)%name=trim(prefix)//'constant'
 if(family==1)then
  params%items(1)%value=param(trim(cstrategies(setting)))
  params%items(2)%value=param(-3)
  if(nout==2)params%items(2)%value=param([0,1])
  params%items(3)%name=trim(prefix)//'random_state';params%items(3)%value=param(seed)
 else
  params%items(1)%value=param(trim(rstrategies(setting)));params%items(2)%value=param(.4_dp)
  if(nout==2)params%items(2)%value=param([.4_dp,1.2_dp])
  params%items(3)%name=trim(prefix)//'quantile';params%items(3)%value=param(.37_dp)
 end if
 call set_search_params(model,params)
 if(nout==1)then
  if(family==1)then
   call fit_search_native(model,x,yi=nint(y(:,1)),sample_weight=w)
  else
   call fit_search_native(model,x,yr=y(:,1),sample_weight=w)
  end if
 else
  call matrix_model_fit(model,x,y,w)
 end if
 pred=matrix_model_predict(model,q);write(v,*)pred
 write(v,*)matrix_model_score(model,q,yq)
 if(family==1)then
  response=matrix_model_response(model,q,'predict_proba');call emit_response(response)
 end if
 allocate(search%estimator,source=model);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
 search%param_grid(1)%axes(1)%name=trim(prefix)//'strategy'
 if(family==1)then
  search%param_grid(1)%axes(1)%values=[(param(trim(cstrategies(j))),j=1,5)]
 else
  search%param_grid(1)%axes(1)%values=[(param(trim(rstrategies(j))),j=1,4)]
 end if
 search%cv=3;search%scoring='auto'
 if(nout==1)then
  call search%fit(x,y(:,1),w)
 else
  call search%fit(x,y,w)
 end if
 write(v,*)search%best_index_,search%best_score_
 write(v,*)search%cv_results_%mean_test_score(:,1)
 write(v,*)search%cv_results_%std_test_score(:,1)
 write(v,*)search%cv_results_%rank_test_score(:,1)
 if(nout==1)then
  if(family==1)then
   vec=real(search%predict_class(q),dp)
  else
   vec=search%predict(q)
  end if
  write(v,*)vec;write(v,*)search%score(q,yq(:,1))
  if(family==1)then
   pred=search%predict_proba(q);write(v,*)pred
  end if
 else
  pred=search%predict_matrix(q);write(v,*)pred;write(v,*)search%score(q,yq)
  if(family==1)then
   response=search%matrix_response(q,'predict_proba');call emit_response(response)
  end if
 end if
 close(v)
contains
 function to_csr(values)result(matrix)
  real(dp),intent(in)::values(:,:)
  type(csr_matrix)::matrix
  matrix=csr_from_dense(values)
 end function
 subroutine emit_response(r)
  type(matrix_prediction),intent(in)::r
  integer::k
  if(allocated(r%outputs))then
   do k=1,size(r%outputs)
    write(v,*)r%outputs(k)%values
   end do
  else
   write(v,*)r%values
  end if
 end subroutine
end program
