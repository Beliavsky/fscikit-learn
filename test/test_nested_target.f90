program test_nested_target
 use sklearn_common,only:dp,require
 use sklearn_pipeline,only:pipeline
 use sklearn_compose,only:transformed_target_regressor
 use sklearn_preprocessing,only:maxabs_scaler,standard_scaler
 use sklearn_function_transformer,only:function_transformer
 use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
 use sklearn_linear_model,only:ridge,elastic_net
 use sklearn_multitask,only:multi_task_elastic_net
 use sklearn_tree,only:decision_tree_regressor
 use sklearn_dummy,only:dummy_regressor
 use sklearn_neighbors,only:kneighbors_regressor
 use sklearn_classic_gradient_boosting,only:gradient_boosting_regressor
 use sklearn_bagging,only:bagging_regressor
 use sklearn_ensemble,only:random_forest_regressor
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_is_nan,ieee_is_negative
 implicit none
 type(transformed_target_regressor)::target,owned
 type(pipeline)::pipe
 class(*),allocatable::regressor
 class(*),allocatable::leaf
 type(csr_matrix)::train,query
 real(dp)::x(24,4),q(7,4),w(24),maximum=0
 real(dp),allocatable::y(:,:),actual(:,:),saved(:,:),v(:),pre(:,:)
 integer::code,wrapper,storage,rank,outputs,weighted,seed,prefit,mapping,accepted,cases,c,u,i,j,groups=0
 character(512)::arg
 call get_command_argument(1,arg)
 if(len_trim(arg)==0)then
   call smoke();print *,'nested target native passed';stop
 end if
 if(trim(arg)=='memory')then
   call memory();stop
 end if
 if(trim(arg)=='classifier'.or.trim(arg)=='transformer')then
   call guard(trim(arg));error stop 'nonregression Pipeline accepted'
 end if
 open(newunit=u,file=trim(arg),status='old');read(u,*)cases
 do c=1,cases
   read(u,*)code,wrapper,storage,rank,outputs,weighted,seed,prefit,mapping,accepted
   if(allocated(y))deallocate(y);allocate(y(24,outputs))
   read(u,*)x;read(u,*)y;read(u,*)w;read(u,*)q
   train=csr_from_dense(x);query=csr_from_dense(q)
   call make_leaf()
   if(allocated(regressor))deallocate(regressor)
   regressor=make_regressor(leaf,wrapper)
   if(prefit==1)then
     pre=y+50
     if(code==5.and.size(pre,2)==1)pre=spread(pre(:,1),2,2)
     if(code==6.or.code==7)pre=reshape(pre(:,1),[24,1])
     if(size(pre,2)==1)then
       call fit_prototype(pre(:,1:1),.true.)
     else
       call fit_prototype(pre,.false.)
     end if
   end if
   target=transformed_target_regressor();call setup_target(target,regressor,mapping)
   if(weighted/=0)then
     call fit(w)
   else
     call fit()
   end if
   call require(accepted/=0,'Source-rejected nested target fit accepted')
   actual=target%predict_matrix(q);call check(reshape(actual,[size(actual)]),'dense prediction')
   saved=actual;actual=target%predict_matrix(query);call check(reshape(actual,[size(actual)]),'CSR prediction')
   actual=target%transformed_predict(q);call check(reshape(actual,[size(actual)]),'dense transformed prediction')
   actual=target%transformed_predict(query);call check(reshape(actual,[size(actual)]),'CSR transformed prediction')
   if(rank==1)then
     call check([target%score(q,y(:7,1),w(:7)),target%score(query,y(:7,1),w(:7))],'vector scores')
     v=target%predict(q);call check(v,'vector prediction')
   else
     call check([target%score(q,y(:7,:),w(:7)),target%score(query,y(:7,:),w(:7))],'matrix scores')
   end if
   call check(real([target%training_dim_,target%n_outputs_,target%n_transformed_outputs_,target%n_features_in_],dp),'target metadata',.true.)
   call inspect(target%regressor_)
   call require(accepted==1,'Source-rejected nested target query accepted')
   owned=target;pre=y;y=y+100;call fit();y=pre
   actual=owned%predict_matrix(q);call require(maxval(abs(actual-saved))<1.e-12_dp,'owned nested target copy')
 end do
 close(u)
 print *,'nested target Source passed',cases,groups,maximum
contains
 subroutine fit_prototype(response,vector)
   real(dp),intent(in)::response(:,:)
   logical,intent(in)::vector
   select type(model=>regressor)
   type is(transformed_target_regressor)
     if(vector)then
       call model%fit(2*x,response(:,1))
     else
       call model%fit(2*x,response)
     end if
   type is(pipeline)
     if(vector)then
       call model%fit(2*x,response(:,1))
     else
       call model%fit(2*x,response)
     end if
   end select
 end subroutine
 recursive subroutine inspect(model)
   class(*),intent(in)::model
   select type(model)
   type is(transformed_target_regressor)
     call check(real([model%training_dim_,model%n_outputs_,model%n_transformed_outputs_,model%n_features_in_],dp),'nested target metadata',.true.)
     call inspect(model%regressor_)
   type is(pipeline)
     call check(real([model%n_features_in_,model%target_rank_],dp),'nested Pipeline metadata',.true.)
     call inspect(model%steps(size(model%steps))%model)
   end select
 end subroutine
 recursive function make_regressor(base,kind)result(model)
   class(*),intent(in)::base
   integer,intent(in)::kind
   class(*),allocatable::model
   type(transformed_target_regressor)::inner,middle
   type(pipeline)::flow
   select case(kind)
   case(0)
     call setup_target(inner,base,0);allocate(model,source=inner)
   case(1)
     call setup_target(inner,base,0);call setup_target(middle,inner,0);allocate(model,source=middle)
   case(2)
     flow=make_pipeline(base,0);call setup_target(inner,flow,0);allocate(model,source=inner)
   case(3)
     call setup_target(inner,base,0);call setup_target(middle,inner,0)
     flow=make_pipeline(middle,0);allocate(model,source=flow)
   case(4)
     flow=make_pipeline(base,1);call setup_target(inner,flow,0);call setup_target(middle,inner,0)
     allocate(model,source=middle)
   end select
 end function
 subroutine fit(weights)
   real(dp),optional,intent(in)::weights(:)
   if(storage==0)then
     if(rank==1)then
       call target%fit(x,y(:,1),weights)
     else
       call target%fit(x,y,weights)
     end if
   else
     if(rank==1)then
       call target%fit(train,y(:,1),weights)
     else
       call target%fit(train,y,weights)
     end if
   end if
 end subroutine
 subroutine make_leaf()
   type(ridge)::r
   type(decision_tree_regressor)::tree
   type(elastic_net)::enet
   type(dummy_regressor)::dummy
   type(kneighbors_regressor)::knn
   type(multi_task_elastic_net)::multi
   type(gradient_boosting_regressor)::boost
   type(bagging_regressor)::bag
   type(random_forest_regressor)::forest
   if(allocated(leaf))deallocate(leaf)
   select case(code)
   case(0)
     r%alpha=.7_dp;r%solver='lsqr';r%tol=1.e-12_dp;allocate(leaf,source=r)
   case(1)
     tree%max_depth=3;tree%random_state=seed;allocate(leaf,source=tree)
   case(2)
     enet%alpha=.03_dp;enet%l1_ratio=.4_dp;enet%max_iter=10000;enet%tol=1.e-10_dp
     enet%warm_start=.true.;allocate(leaf,source=enet)
   case(3);allocate(leaf,source=dummy)
   case(4);knn%n_neighbors=1;allocate(leaf,source=knn)
   case(5)
     multi%alpha=.03_dp;multi%l1_ratio=.4_dp;multi%max_iter=10000;multi%tol=1.e-10_dp
     multi%warm_start=.true.;allocate(leaf,source=multi)
   case(6)
     boost%n_estimators=3;boost%max_depth=2;boost%learning_rate=.13_dp;boost%warm_start=.true.
     boost%random_state=seed;allocate(leaf,source=boost)
   case(7)
     tree%max_depth=2;bag%n_estimators=3;bag%random_state=seed;bag%warm_start=.true.
     allocate(bag%estimator,source=tree);allocate(leaf,source=bag)
   case(8)
     forest%n_estimators=3;forest%max_depth=3;forest%random_state=seed;forest%warm_start=.true.
     allocate(leaf,source=forest)
   end select
 end subroutine
 recursive function make_pipeline(base,kind)result(model)
   class(*),intent(in)::base
   integer,intent(in)::kind
   type(pipeline)::model,inner
   type(maxabs_scaler)::scale
   type(function_transformer)::encode
   type(transformed_target_regressor)::nested
   class(*),allocatable::tail
   allocate(tail,source=base)
   encode%func_dense_to_csr=>to_sparse;encode%func_csr=>sparse_identity;encode%check_inverse=.false.
   encode%feature_names_out='one-to-one'
   if(kind==3)then
     inner=make_pipeline(base,0);call setup_target(nested,inner,0)
     deallocate(tail);allocate(tail,source=nested)
   else if(kind==4)then
     inner=make_pipeline(base,0);deallocate(tail);allocate(tail,source=inner)
   end if
   if(kind==2)then
     allocate(inner%steps(2));inner%steps(1)%name='encode';inner%steps(2)%name='scale'
     allocate(inner%steps(1)%model,source=encode);allocate(inner%steps(2)%model,source=scale)
     allocate(model%steps(2));model%steps(1)%name='prefix';allocate(model%steps(1)%model,source=inner)
   else if(kind==1)then
     allocate(model%steps(3));model%steps(1)%name='encode';model%steps(2)%name='scale'
     allocate(model%steps(1)%model,source=encode);allocate(model%steps(2)%model,source=scale)
   else
     allocate(model%steps(2));model%steps(1)%name='scale';allocate(model%steps(1)%model,source=scale)
   end if
   model%steps(size(model%steps))%name='leaf';allocate(model%steps(size(model%steps))%model,source=tail)
 end function
 subroutine setup_target(model,base,kind)
   type(transformed_target_regressor),intent(out)::model
   class(*),intent(in)::base
   integer,intent(in)::kind
   type(standard_scaler)::scale
   type(function_transformer)::f
   allocate(model%regressor,source=base)
   select case(kind)
   case(0);allocate(model%transformer,source=scale)
   case(1);f%func=>log_map;f%inverse_func=>exp_map;allocate(model%transformer,source=f)
   case(2);f%func=>expand_map;f%inverse_func=>unexpand_map;allocate(model%transformer,source=f)
   case(3)
     f%func=>reduce_map;f%inverse_func=>unreduce_map;f%check_inverse=.false.
     allocate(model%transformer,source=f);model%check_inverse=.false.
   end select
 end subroutine
 function to_sparse(a)result(b)
   real(dp),intent(in)::a(:,:)
   type(csr_matrix)::b
   b=csr_from_dense(a)
 end function
 function sparse_identity(a)result(b)
   type(csr_matrix),intent(in)::a
   type(csr_matrix)::b
   b=a
 end function
 function log_map(a)result(b)
   real(dp),intent(in)::a(:,:)
   real(dp),allocatable::b(:,:)
   b=log(1+a)
 end function
 function exp_map(a)result(b)
   real(dp),intent(in)::a(:,:)
   real(dp),allocatable::b(:,:)
   b=exp(a)-1
 end function
 function expand_map(a)result(b)
   real(dp),intent(in)::a(:,:)
   real(dp),allocatable::b(:,:)
   allocate(b(size(a,1),2*size(a,2)));b(:,:size(a,2))=a;b(:,size(a,2)+1:)=2*a+1
 end function
 function unexpand_map(a)result(b)
   real(dp),intent(in)::a(:,:)
   real(dp),allocatable::b(:,:)
   b=a(:,:size(a,2)/2)
 end function
 function reduce_map(a)result(b)
   real(dp),intent(in)::a(:,:)
   real(dp),allocatable::b(:,:)
   b=reshape(sum(a,dim=2),[size(a,1),1])
 end function
 function unreduce_map(a)result(b)
   real(dp),intent(in)::a(:,:)
   real(dp),allocatable::b(:,:)
   b=spread(a(:,1)/3,2,3)
 end function
 subroutine check(a,name,exact)
   real(dp),intent(in)::a(:)
   character(*),intent(in)::name
   logical,optional,intent(in)::exact
   real(dp),allocatable::expected(:)
   real(dp)::error
   integer::n,k
   read(u,*)n;call require(n==size(a),'nested target reference shape '//name)
   allocate(expected(n));read(u,*)expected;error=0
   do k=1,n
     if(ieee_is_nan(expected(k)))then
       call require(ieee_is_nan(a(k)),'nested target NaN mask '//name)
     else if(.not.ieee_is_finite(expected(k)))then
       call require(.not.ieee_is_finite(a(k)).and..not.ieee_is_nan(a(k)),'nested target infinity mask '//name)
       call require(ieee_is_negative(a(k)).eqv.ieee_is_negative(expected(k)),'nested target infinity sign '//name)
     else
       call require(ieee_is_finite(a(k)),'nested target nonfinite '//name)
       error=max(error,abs(a(k)-expected(k))/(1+abs(expected(k))))
     end if
   end do
   maximum=max(maximum,error)
   if(error>3.e-8_dp.or.(present(exact).and.error/=0))then
     print *,'case',c,code,wrapper,storage,rank,outputs,weighted,seed,prefit,mapping,trim(name),error
     call require(.false.,'nested target mismatch')
   end if
   groups=groups+1
 end subroutine
 subroutine smoke()
   type(dummy_regressor)::dummy
   real(dp)::features(8,2),responses(8,2)
   features=1;responses(:,1)=[(real(i,dp),i=1,8)];responses(:,2)=2*responses(:,1)
   regressor=make_regressor(dummy,4);call setup_target(target,regressor,0)
   call target%fit(csr_from_dense(features),responses);actual=target%predict_matrix(features)
   call require(maxval(abs(actual(:,1)-4.5_dp))<1.e-12_dp,'nested nested target mean')
 end subroutine
 subroutine guard(mode)
   use sklearn_dummy,only:dummy_classifier
   character(*),intent(in)::mode
   type(dummy_classifier)::classifier
   type(maxabs_scaler)::scale
   real(dp)::features(8,2),responses(8)
   features=1;responses=1
   if(mode=='classifier')then
     pipe=make_pipeline(classifier,0)
   else
     allocate(pipe%steps(1));pipe%steps(1)%name='scale';allocate(pipe%steps(1)%model,source=scale)
   end if
   call setup_target(target,pipe,0);call target%fit(features,responses)
 end subroutine
 subroutine memory()
   type(dummy_regressor)::dummy
   type(csr_matrix)::wide
   real(dp)::responses(1000,3)
   wide%n_rows=1000;wide%n_cols=20000;allocate(wide%indptr(1001),wide%indices(2000),wide%data(2000))
   do i=1,1000
     wide%indptr(i)=2*i-1;wide%indices(2*i-1:2*i)=[1,20000];wide%data(2*i-1:2*i)=1
     responses(i,:)=[real(i,dp),real(mod(i,7),dp),real(mod(i,3),dp)]
   end do
   wide%indptr(1001)=2001;regressor=make_regressor(dummy,4);call setup_target(target,regressor,0)
   call target%fit(wide,responses);actual=target%predict_matrix(wide)
   call require(all(ieee_is_finite(actual)).and.all(shape(actual)==[1000,3]),'wide nested target shape')
   print *,'wide nested target memory passed'
 end subroutine
end program
