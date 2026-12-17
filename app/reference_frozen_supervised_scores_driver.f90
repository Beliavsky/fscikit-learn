program reference_frozen_supervised_scores_driver
 use sklearn,only:dp,frozen_estimator,pipeline,standard_scaler,ridge,decision_tree_regressor,random_forest_regressor, &
 bagging_regressor,kneighbors_regressor,tweedie_regressor,decision_tree_classifier,random_forest_classifier,kneighbors_classifier,csr_from_dense
 use sklearn_response_storage,only:matrix_prediction
 use sklearn_probability_storage,only:multioutput_probability
 implicit none
 type(ridge)::rg
 type(decision_tree_regressor)::tr
 type(random_forest_regressor)::fr
 type(bagging_regressor)::br
 type(kneighbors_regressor)::nr
 type(tweedie_regressor)::glm
 type(decision_tree_classifier)::tc
 type(random_forest_classifier)::fc
 type(kneighbors_classifier)::nc
 class(*),allocatable,target::base
 type(frozen_estimator),target::inner,mid
 type(frozen_estimator)::outer
 type(pipeline),target::chain
 type(standard_scaler)::scale
 type(matrix_prediction)::response
 real(dp),allocatable::x(:,:),q(:,:),train(:,:),y(:,:),truth(:,:),w(:),sw(:),a(:,:)
 integer,allocatable::labels(:,:)
 real(dp)::value
 integer::input,output,n,m,p,k,outputs,role,column,dtype,i,method
 character(512)::arg
 call get_command_argument(1,arg);open(newunit=input,file=trim(arg),status='old')
 read(input,*)n,m,p,k,outputs,role,column,dtype
 allocate(x(n,p),q(m,p),y(n,outputs),truth(m,outputs),w(n),sw(m),labels(n,outputs))
 do i=1,n;read(input,*)x(i,:),y(i,:),w(i);enddo
 do i=1,m;read(input,*)q(i,:),truth(i,:),sw(i);enddo
 close(input);labels=int(y)
 call get_command_argument(2,arg);open(newunit=output,file=trim(arg),status='replace')
 rg%alpha=.5_dp;rg%solver='lsqr';rg%tol=1.e-12_dp
 tr%max_depth=4;tr%random_state=7;fr%n_estimators=3;fr%max_depth=4;fr%random_state=7
 br%n_estimators=3;br%random_state=7;nr%n_neighbors=3;nr%algorithm='brute'
 glm%power=1;glm%alpha=.1_dp;glm%link='log';glm%tol=1.e-10_dp;glm%max_iter=1000
 tc%max_depth=4;tc%random_state=7;fc%n_estimators=3;fc%max_depth=4;fc%random_state=7;nc%n_neighbors=3;nc%algorithm='brute'
 select case(k)
 case(1);allocate(base,source=rg)
 case(2);allocate(base,source=tr)
 case(3);allocate(base,source=fr)
 case(4);allocate(base,source=br)
 case(5);allocate(base,source=nr)
 case(6);allocate(base,source=glm)
 case(7);allocate(base,source=tc)
 case(8);allocate(base,source=fc)
 case(9);allocate(base,source=nc)
 end select
 train=x
 if(role>=2)then
  scale%with_mean=.false.;call scale%fit(x);train=scale%transform(x)
 endif
 if(role==2)w=1
 select type(base)
 class is(ridge)
  if(outputs==1.and.column==0)then
   call base%fit(train,y(:,1),w)
  else
   call base%fit(train,y,w)
  endif
 type is(tweedie_regressor);call base%fit(train,y(:,1),w)
 class is(decision_tree_regressor)
  if(outputs==1.and.column==0)then
   call base%fit(train,y(:,1),w)
  else
   call base%fit(train,y,w)
  endif
 class is(random_forest_regressor)
  if(outputs==1.and.column==0)then
   call base%fit(train,y(:,1),w)
  else
   call base%fit(train,y,w)
  endif
 type is(bagging_regressor)
  if(outputs==1.and.column==0)then
   call base%fit(train,y(:,1),sample_weight=w)
  else
   call base%fit(train,y,sample_weight=w)
  endif
 type is(kneighbors_regressor)
  if(outputs==1.and.column==0)then
   call base%fit(train,y(:,1))
  else
   call base%fit(train,y)
  endif
 class is(decision_tree_classifier)
  if(outputs==1.and.column==0)then
   call base%fit(train,labels(:,1),w)
  else
   call base%fit(train,labels,w)
  endif
 class is(random_forest_classifier)
  if(outputs==1.and.column==0)then
   call base%fit(train,labels(:,1),w)
  else
   call base%fit(train,labels,w)
  endif
 type is(kneighbors_classifier)
  if(outputs==1.and.column==0)then
   call base%fit(train,labels(:,1))
  else
   call base%fit(train,labels)
  endif
 end select
 call inner%set_params(base)
 select case(role)
 case(0);call outer%set_params(base)
 case(1);call mid%set_params(inner);call outer%set_params(mid)
 case(2,3)
  allocate(chain%steps(2));chain%steps(1)%name='scale';chain%steps(2)%name='est'
  allocate(chain%steps(1)%model,source=scale)
  if(role==2)then
   allocate(chain%steps(2)%model,source=base)
  else
   allocate(chain%steps(2)%model,source=inner)
  endif
  if(outputs==1.and.(column==0.or.k==6))then
   if(k>=7)then
    call chain%fit(x,labels(:,1))
   else
    call chain%fit(x,y(:,1))
   endif
  else
   if(k>=7)then
    call chain%fit(x,labels)
   else
    call chain%fit(x,y)
   endif
  endif
  call outer%set_params(chain)
 end select
 response=outer%response_matrix(q,'predict');call emit('predict',reshape(response%values,[size(response%values)]))
 call emit('shape',real([size(response%values,1),size(response%values,2)],dp))
 do method=0,3
  if(outputs==1.and.column==0)then
   if(dtype==0)then
    select case(method)
    case(0);value=outer%score(q,truth(:,1))
    case(1);value=outer%score(q,truth(:,1),sw)
    case(2);value=outer%score(csr_from_dense(q),truth(:,1))
    case(3);value=outer%score(csr_from_dense(q),truth(:,1),sw)
    end select
   else
    select case(method)
    case(0);value=outer%score(q,int(truth(:,1)))
    case(1);value=outer%score(q,int(truth(:,1)),sw)
    case(2);value=outer%score(csr_from_dense(q),int(truth(:,1)))
    case(3);value=outer%score(csr_from_dense(q),int(truth(:,1)),sw)
    end select
   endif
  else
   if(dtype==0)then
    select case(method)
    case(0);value=outer%score(q,truth)
    case(1);value=outer%score(q,truth,sw)
    case(2);value=outer%score(csr_from_dense(q),truth)
    case(3);value=outer%score(csr_from_dense(q),truth,sw)
    end select
   else
    select case(method)
    case(0);value=outer%score(q,int(truth))
    case(1);value=outer%score(q,int(truth),sw)
    case(2);value=outer%score(csr_from_dense(q),int(truth))
    case(3);value=outer%score(csr_from_dense(q),int(truth),sw)
    end select
   endif
  endif
  call emit_score(method,value)
  if(outputs==1.and.column==0)then
   if(dtype==0)then
    select case(method)
    case(0);value=outer%score_mutable(q,truth(:,1))
    case(1);value=outer%score_mutable(q,truth(:,1),sw)
    case(2);value=outer%score_mutable(csr_from_dense(q),truth(:,1))
    case(3);value=outer%score_mutable(csr_from_dense(q),truth(:,1),sw)
    end select
   else
    select case(method)
    case(0);value=outer%score_mutable(q,int(truth(:,1)))
    case(1);value=outer%score_mutable(q,int(truth(:,1)),sw)
    case(2);value=outer%score_mutable(csr_from_dense(q),int(truth(:,1)))
    case(3);value=outer%score_mutable(csr_from_dense(q),int(truth(:,1)),sw)
    end select
   endif
  else
   if(dtype==0)then
    select case(method)
    case(0);value=outer%score_mutable(q,truth)
    case(1);value=outer%score_mutable(q,truth,sw)
    case(2);value=outer%score_mutable(csr_from_dense(q),truth)
    case(3);value=outer%score_mutable(csr_from_dense(q),truth,sw)
    end select
   else
    select case(method)
    case(0);value=outer%score_mutable(q,int(truth))
    case(1);value=outer%score_mutable(q,int(truth),sw)
    case(2);value=outer%score_mutable(csr_from_dense(q),int(truth))
    case(3);value=outer%score_mutable(csr_from_dense(q),int(truth),sw)
    end select
   endif
  endif
  call emit_mutable_score(method,value)
 enddo
 response=outer%response_matrix(csr_from_dense(q),'predict');call emit('after',reshape(response%values,[size(response%values)]))
 response=outer%response_matrix(q,'predict');call emit('again',reshape(response%values,[size(response%values)]))
 close(output)
 contains
 subroutine emit(name,values)
 character(*),intent(in)::name
 real(dp),intent(in)::values(:)
 write(output,'(a,*(1x,es25.16e3))')name,values
 end subroutine
 subroutine emit_mutable_score(code,value)
 integer,intent(in)::code
 real(dp),intent(in)::value
 character(32)::name
 write(name,'(a,i0)')'mutable_score',code;call emit(trim(name),[value])
 end subroutine
 subroutine emit_score(code,value)
 integer,intent(in)::code
 real(dp),intent(in)::value
 character(32)::name
 write(name,'(a,i0)')'score',code;call emit(trim(name),[value])
 end subroutine
end program
