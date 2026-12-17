program reference_theil_storage
 use sklearn_common,only:dp
 use sklearn_linear_model,only:theil_sen_regressor
 use sklearn_pipeline,only:pipeline
 use sklearn_sparse,only:csr_matrix
 use sklearn_csc,only:csc_matrix
 use sklearn_legacy_rng,only:legacy_random_state
 use sklearn_matrix_regression,only:predict_matrix_regressor
 implicit none
 type(theil_sen_regressor)::model
 type(pipeline)::chain
 type(csr_matrix)::csr
 type(csc_matrix)::csc
 type(legacy_random_state)::state,probe
 real(dp),allocatable::x(:,:),y(:),q(:,:),target(:),weight(:),pred(:),wrapped(:,:),saved_data(:)
 integer,allocatable::saved_indices(:),saved_pointer(:)
 integer::u,v,n,p,m,kind,layout,mode,seed,intercept,sub,cap,stage,i,count,outer
 real(dp)::discard,scores(4),raw(16),normal(2)
 logical::column,preserved
 character(512)::file
 call get_command_argument(1,file);open(newunit=u,file=trim(file),status='old')
 call get_command_argument(2,file);open(newunit=v,file=trim(file),status='replace')
 read(u,*)n,p,m,kind,layout,mode,seed,intercept,sub,cap
 allocate(x(n,p),y(n),target(m),weight(m))
 do i=1,n
  read(u,*)x(i,:),y(i)
 enddo
 do i=1,m
  read(u,*)target(i),weight(i)
 enddo
 if(layout==0)then
  allocate(q(m,p))
  do i=1,m
   read(u,*)q(i,:)
  enddo
 else
  read(u,*)count
  outer=m;if(layout==2)outer=p
  allocate(saved_data(count),saved_indices(count),saved_pointer(outer+1))
  read(u,*)saved_pointer;read(u,*)saved_indices;read(u,*)saved_data
  if(layout==1)then
   csr%n_rows=m;csr%n_cols=p;csr%data=saved_data;csr%indices=saved_indices;csr%indptr=saved_pointer
  else
   csc%n_rows=m;csc%n_cols=p;csc%data=saved_data;csc%indices=saved_indices;csc%indptr=saved_pointer
  endif
 endif
 close(u)
 model%fit_intercept=intercept==1;model%random_state=seed;model%n_subsamples=sub
 model%max_subpopulation=cap;model%tol=1.e-6_dp
 call state%seed(seed);discard=state%normal();discard=state%uniform()
 if(kind>=2)then
  allocate(chain%steps(1));chain%steps(1)%name='model';allocate(chain%steps(1)%model,source=model)
 endif
 do stage=1,2
  column=mod(kind,2)==1;if(stage==2)column=.not.column
  if(kind>=2)then
   if(column)then
    call chain%fit(x,reshape(y,[n,1]))
   else
    call chain%fit(x,y)
   endif
   select type(leaf=>chain%steps(1)%model)
   type is(theil_sen_regressor);model=leaf
   end select
  else if(mode==1)then
   if(column)then
    call model%fit(x,reshape(y,[n,1]),random_state=state)
   else
    call model%fit(x,y,random_state=state)
   endif
  else
   if(column)then
    call model%fit(x,reshape(y,[n,1]))
   else
    call model%fit(x,y)
   endif
  endif
  select case(layout)
  case(0)
   pred=model%predict(q)
   scores=[model%score(q,target),model%score(q,target,weight), &
    model%score(q,reshape(target,[m,1])),model%score(q,reshape(target,[m,1]),weight)]
   wrapped=predict_matrix_regressor(model,q)
   if(kind>=2)then
    pred=chain%predict(q);wrapped=chain%predict_matrix(q)
    scores=[chain%score(q,target),chain%score(q,target,weight), &
     chain%score(q,reshape(target,[m,1])),chain%score(q,reshape(target,[m,1]),weight)]
   endif
   preserved=.true.
  case(1)
   pred=model%predict(csr)
   scores=[model%score(csr,target),model%score(csr,target,weight), &
    model%score(csr,reshape(target,[m,1])),model%score(csr,reshape(target,[m,1]),weight)]
   wrapped=predict_matrix_regressor(model,csr)
   if(kind>=2)then
    pred=chain%predict(csr);wrapped=chain%predict_matrix(csr)
    scores=[chain%score(csr,target),chain%score(csr,target,weight), &
     chain%score(csr,reshape(target,[m,1])),chain%score(csr,reshape(target,[m,1]),weight)]
   endif
   preserved=all(csr%data==saved_data).and.all(csr%indices==saved_indices).and.all(csr%indptr==saved_pointer)
  case(2)
   pred=model%predict(csc)
   scores=[model%score(csc,target),model%score(csc,target,weight), &
    model%score(csc,reshape(target,[m,1])),model%score(csc,reshape(target,[m,1]),weight)]
   wrapped=reshape(pred,[m,1])
   ! Pipeline's public compressed input format is CSR; direct CSC is tested here.
   preserved=all(csc%data==saved_data).and.all(csc%indices==saved_indices).and.all(csc%indptr==saved_pointer)
  end select
  write(v,*)model%n_subpopulation_,model%n_subsamples_,model%n_iter_,model%n_features_in_,model%n_targets_,merge(1,0,model%matrix_target_)
  write(v,*)model%coef_,model%intercept_,model%breakdown_
  write(v,*)model%subsets_
  write(v,*)pred
  write(v,*)scores
  probe=state
  do i=1,16
   raw(i)=real(probe%raw_uint32(),dp)
  enddo
  do i=1,2
   normal(i)=probe%normal()
  enddo
  write(v,*)raw;write(v,*)normal
  write(v,*)merge(1,0,preserved)
  write(v,*)wrapped
 enddo
 close(v)
end program
