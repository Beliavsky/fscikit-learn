program test_bagging_joint
 use sklearn_common,only:dp,require
 use sklearn_bagging,only:bagging_regressor
 use sklearn_linear_model,only:ridge,linear_regression,elastic_net
 use sklearn_tree,only:decision_tree_regressor,extra_tree_regressor
 use sklearn_dummy,only:dummy_regressor
 use sklearn_neighbors,only:kneighbors_regressor
 use sklearn_kernel_ridge,only:kernel_ridge
 use sklearn_neural_network,only:mlp_regressor
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_csc,only:csc_from_csr
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 implicit none
 type(bagging_regressor)::model,owned
 class(*),allocatable::leaf
 type(csr_matrix)::train,query
 real(dp)::x(24,4),q(7,4),w(24),maximum=0
 real(dp),allocatable::y(:,:),a(:,:),saved(:,:),v(:),expected(:)
 integer::code,storage,outputs,weighted,sampling,warm,oob,accepted,cases,c,u,i,j,b,n,groups=0
 character(512)::arg
 call get_command_argument(1,arg)
 if(len_trim(arg)==0)then
   x=1;outputs=3;allocate(y(24,3));y=1;model%n_estimators=3
   call model%fit(csr_from_dense(x),y);a=model%predict_matrix(x)
   call require(all(shape(a)==[24,3]).and.all(a==1),'joint Bagging smoke')
   print *,'joint Bagging native passed';stop
 end if
 open(newunit=u,file=trim(arg),status='old');read(u,*)cases
 do c=1,cases
   read(u,*)code,storage,outputs,weighted,sampling,warm,oob,accepted
   if(allocated(y))deallocate(y);allocate(y(24,outputs));read(u,*)x;read(u,*)y;read(u,*)w;read(u,*)q
   train=csr_from_dense(x);query=csr_from_dense(q);call make_leaf()
   model=bagging_regressor();model%n_estimators=4;model%random_state=17;model%warm_start=warm==1;model%oob_score=oob==1
   allocate(model%estimator,source=leaf)
   select case(sampling)
   case(0);model%max_samples_fraction=.65_dp;model%max_features_fraction=.75_dp
   case(1);model%max_samples=13;model%max_features=4;model%bootstrap_features=.true.
   case(2);model%max_samples=20;model%max_features=3;model%bootstrap=.false.
   end select
   if(warm==1)then
     model%n_estimators=2;call fit();model%n_estimators=4
   end if
   call fit();call require(accepted==1,'Source-rejected joint Bagging fit accepted')
   a=model%predict_matrix(q);call check(reshape(a,[size(a)]),'dense prediction');saved=a
   a=model%predict_matrix(query);call check(reshape(a,[size(a)]),'CSR prediction')
   call check([model%score(q,y(:7,:),w(:7)),model%score(query,y(:7,:),w(:7))],'joint scores')
   if(outputs==1)then
     v=model%predict(q);call check(v,'squeezed prediction')
   end if
   call check(real([model%n_features_in_,model%n_outputs_,model%n_estimators_,model%max_samples_,model%max_features_],dp),'fit metadata',.true.)
   call check(real(model%seeds_,dp),'member seeds',.true.)
   do b=1,size(model%estimators_)
     call check(real(model%estimators_features_(b)%values,dp),'features',.true.)
     call check(real(model%estimators_samples_(b)%values,dp),'samples',.true.)
   end do
   model%n_estimators=2;a=model%predict_matrix(q);call check(reshape(a,[size(a)]),'changed configured count');model%n_estimators=4
   owned=model;model%warm_start=.false.;y=y+100;call fit();a=owned%predict_matrix(q)
   call require(maxval(abs(a-saved))<1.e-12_dp,'joint Bagging assignment retains fit')
 end do
 close(u);print *,'joint Bagging Source passed',cases,groups,maximum
contains
 subroutine fit()
   select case(storage)
   case(0)
     if(weighted==1)then
       call model%fit(x,y,sample_weight=w)
     else
       call model%fit(x,y)
     end if
   case(1)
     if(weighted==1)then
       call model%fit(train,y,sample_weight=w)
     else
       call model%fit(train,y)
     end if
   case(2)
     if(weighted==1)then
       call model%fit(csc_from_csr(train),y,sample_weight=w)
     else
       call model%fit(csc_from_csr(train),y)
     end if
   end select
 end subroutine
 subroutine make_leaf()
   type(decision_tree_regressor)::tree
   type(extra_tree_regressor)::extra
   type(ridge)::r
   type(linear_regression)::linear
   type(elastic_net)::enet
   type(kneighbors_regressor)::knn
   type(dummy_regressor)::dummy
   type(kernel_ridge)::kernel
   type(mlp_regressor)::mlp
   if(allocated(leaf))deallocate(leaf)
   select case(code)
   case(0);allocate(leaf,source=tree)
   case(1);tree%max_depth=3;allocate(leaf,source=tree)
   case(2);extra%max_depth=3;allocate(leaf,source=extra)
   case(3);r%alpha=.7_dp;r%solver='lsqr';r%tol=1.e-12_dp;allocate(leaf,source=r)
   case(4);allocate(leaf,source=linear)
   case(5)
     enet%alpha=.03_dp;enet%l1_ratio=.4_dp;enet%tol=1.e-10_dp;enet%max_iter=10000
     enet%warm_start=.true.;allocate(leaf,source=enet)
   case(6);knn%n_neighbors=1;allocate(leaf,source=knn)
   case(7);allocate(leaf,source=dummy)
   case(8);kernel%alpha=.7_dp;allocate(leaf,source=kernel)
   case(9)
     mlp%hidden_layer_sizes=[3];mlp%solver='sgd';mlp%learning_rate_init=.01_dp;mlp%max_iter=3;mlp%tol=0
     mlp%warm_start=.true.;allocate(leaf,source=mlp)
   end select
 end subroutine
 subroutine check(a,name,exact)
   real(dp),intent(in)::a(:)
   character(*),intent(in)::name
   logical,optional,intent(in)::exact
   real(dp)::error
   read(u,*)n;call require(n==size(a),'joint Bagging reference shape '//name)
   if(allocated(expected))deallocate(expected);allocate(expected(n));read(u,*)expected
   call require(all(ieee_is_finite(a)),'joint Bagging nonfinite '//name)
   error=maxval(abs(a-expected)/(1+abs(expected)));maximum=max(maximum,error)
   if(error>3.e-8_dp.or.(present(exact).and.error/=0))then
     print *,'case',c,code,storage,outputs,weighted,sampling,warm,oob,trim(name),error
     call require(.false.,'joint Bagging mismatch')
   end if
   groups=groups+1
 end subroutine
end program
