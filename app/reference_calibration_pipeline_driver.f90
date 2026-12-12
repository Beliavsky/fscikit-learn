program reference_calibration_pipeline_driver
 use sklearn_common,only:dp
 use sklearn_calibrated_classifier,only:calibrated_classifier_cv
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_svm,only:svc,nu_svc
 use sklearn_naive_bayes,only:multinomial_nb,bernoulli_nb,complement_nb
 use sklearn_linear_model,only:logistic_regression
 use sklearn_neighbors,only:kneighbors_classifier
 use, intrinsic::iso_fortran_env,only:int64
 use sklearn_calibration_bases,only:calibration_base_train,calibration_base_response
 use sklearn_tree,only:decision_tree_classifier,extra_tree_classifier
 use sklearn_ensemble,only:random_forest_classifier,extra_trees_classifier
 use sklearn_ridge_classification,only:ridge_classifier,ridge_classifier_cv
 use sklearn_svm,only:linear_svc
 use sklearn_sgd,only:sgd_classifier
 use sklearn_linear_model,only:perceptron,passive_aggressive_classifier
 use sklearn_neural_network,only:mlp_classifier
 use sklearn_dummy,only:dummy_classifier
 use sklearn_adaboost,only:adaboost_classifier
 use sklearn_frozen,only:frozen_estimator
 use sklearn_pipeline,only:pipeline
 use sklearn_preprocessing,only:standard_scaler,minmax_scaler
 use sklearn_polynomial,only:polynomial_features
 use sklearn_decomposition,only:pca
 use sklearn_naive_bayes,only:gaussian_nb
 implicit none
 type(calibrated_classifier_cv)::model
 type(pipeline)::wrapper,inner
 type(standard_scaler)::scale
 type(minmax_scaler)::minimum
 type(polynomial_features)::polynomial
 type(pca)::components
 class(*),allocatable,target::base,live
 type(csr_matrix)::sx,sq
 real(dp),allocatable::x(:,:),q(:,:),w(:),qw(:),p(:,:),before(:,:),after(:,:)
 integer,allocatable::y(:),truth(:),prediction(:)
 integer::u,v,cases,id,n,d,m,family,method,ensemble,prefit,weighted,trained,storage,pairwise,shape,nfold,fold,nt,nv
 logical::unchanged
 real(dp)::score
 character(512)::input_file,output_file
 call get_command_argument(1,input_file);call get_command_argument(2,output_file)
 open(newunit=u,file=trim(input_file),status='old');open(newunit=v,file=trim(output_file),status='replace')
 read(u,*)cases
 do id=1,cases
  read(u,*)n,d,m,family,method,ensemble,prefit,weighted,trained,storage,pairwise,shape,nfold
  allocate(x(n,d),q(m,d),y(n),truth(m),w(n),qw(m))
  read(u,*)x;read(u,*)y;read(u,*)w;read(u,*)q;read(u,*)truth;read(u,*)qw
  sx=stored(x,storage);sq=stored(q,storage)
  select case(family)
  case(0)
   allocate(svc::base)
   select type(base)
   type is(svc)
    base%c=1.3_dp;base%gamma=.4_dp;base%tol=1.e-6_dp;base%random_state=17;base%max_iter=10000
    if(pairwise==1)base%kernel='precomputed'

   end select
  case(1)
   allocate(nu_svc::base)
   select type(base)
   type is(nu_svc)
    base%nu=.1_dp;base%gamma=.4_dp;base%tol=1.e-6_dp;base%random_state=17;base%max_iter=10000
    if(pairwise==1)base%kernel='precomputed'

   end select
  case(2)
   allocate(logistic_regression::base)
   select type(base)
   type is(logistic_regression)
    base%c=.7_dp;base%solver='newton-cg';base%max_iter=1000;base%tol=1.e-10_dp;base%warm_start=.true.
   end select
  case(3)
   allocate(multinomial_nb::base)
  case(4)
   allocate(bernoulli_nb::base)
  case(5)
   allocate(complement_nb::base)
  case(6)
   allocate(kneighbors_classifier::base)
   select type(base)
   type is(kneighbors_classifier)
    base%n_neighbors=3;base%weights='distance';base%search_%algorithm='brute'
    if(pairwise==1)base%metric='precomputed'
   end select
  case(7)
   allocate(decision_tree_classifier::base)
   select type(base)
   type is(decision_tree_classifier)
    base%max_depth=3;base%random_state=17
   end select
  case(8)
   allocate(extra_tree_classifier::base)
   select type(base)
   type is(extra_tree_classifier)
    base%max_depth=3;base%random_state=17
   end select
  case(9)
   allocate(random_forest_classifier::base)
   select type(base)
   type is(random_forest_classifier)
    base%n_estimators=7;base%max_depth=3;base%random_state=17;base%warm_start=.true.
   end select
  case(10)
   allocate(extra_trees_classifier::base)
   select type(base)
   type is(extra_trees_classifier)
    base%n_estimators=7;base%max_depth=3;base%random_state=17;base%warm_start=.true.
   end select
  case(11)
   allocate(ridge_classifier::base)
   select type(base)
   type is(ridge_classifier)
    base%alpha=.7_dp;base%solver='lsqr';base%tol=1.e-10_dp
   end select
  case(12)
   allocate(ridge_classifier_cv::base)
  case(13)
   allocate(linear_svc::base)
   select type(base)
   type is(linear_svc)
    base%c=.7_dp;base%tol=1.e-10_dp;base%max_iter=10000
   end select
  case(14)
   allocate(sgd_classifier::base)
   select type(base)
   type is(sgd_classifier)
    base%loss='log_loss';base%learning_rate='optimal';base%shuffle=.true.;base%random_state=17;base%max_iter=20;base%tol=-1;base%warm_start=.true.
   end select
  case(15)
   allocate(perceptron::base)
   select type(base)
   type is(perceptron)
    base%random_state=17;base%max_iter=20;base%tol=-1;base%warm_start=.true.
   end select
  case(16)
   allocate(passive_aggressive_classifier::base)
   select type(base)
   type is(passive_aggressive_classifier)
    base%random_state=17;base%max_iter=20;base%tol=-1;base%warm_start=.true.
   end select
  case(17)
   allocate(mlp_classifier::base)
   select type(base)
   type is(mlp_classifier)
    base%hidden_layer_sizes=[3];base%solver='adam';base%max_iter=15;base%random_state=17;base%warm_start=.true.;base%tol=0
   end select
  case(18)
   allocate(dummy_classifier::base)
   select type(base)
   type is(dummy_classifier)
    base%strategy='prior'
   end select
  case(19)
   allocate(adaboost_classifier::base)
   select type(base)
   type is(adaboost_classifier)
    base%n_estimators=7;base%random_state=17
   end select
  case(20)
   allocate(gaussian_nb::base)
  end select
  wrapper=pipeline();inner=pipeline();scale=standard_scaler()
  scale%with_mean=storage==0
  if(shape==5)then
   allocate(wrapper%steps(1));wrapper%steps(1)%name='clf';call move_alloc(base,wrapper%steps(1)%model)
  else if(shape==6)then
   allocate(inner%steps(1));inner%steps(1)%name='clf';call move_alloc(base,inner%steps(1)%model)
   allocate(wrapper%steps(1));wrapper%steps(1)%name='inner';allocate(wrapper%steps(1)%model,source=inner)
  else
   allocate(wrapper%steps(2));wrapper%steps(1)%name='transform';wrapper%steps(2)%name='clf'
   select case(shape)
   case(0);allocate(wrapper%steps(1)%model,source=scale);call move_alloc(base,wrapper%steps(2)%model)
   case(1);allocate(wrapper%steps(1)%model,source=minimum);call move_alloc(base,wrapper%steps(2)%model)
   case(2);wrapper%steps(1)%action='passthrough';call move_alloc(base,wrapper%steps(2)%model)
   case(3)
    allocate(wrapper%steps(1)%model,source=scale)
    allocate(inner%steps(2));inner%steps(1)%name='polynomial';allocate(inner%steps(1)%model,source=polynomial)
    inner%steps(2)%name='clf';call move_alloc(base,inner%steps(2)%model)
    allocate(wrapper%steps(2)%model,source=inner)
   case(4)
    components=pca();components%n_components=2;components%svd_solver='covariance_eigh'
    allocate(wrapper%steps(1)%model,source=components);call move_alloc(base,wrapper%steps(2)%model)
   end select
  endif
  allocate(base,source=wrapper)
  if(trained>0.or.prefit==1)then
   call train_base();before=base_response()
   if(trained==2)then
    allocate(live,source=base);deallocate(base);allocate(frozen_estimator::base)
    select type(base)
    type is(frozen_estimator);base%estimator=>live
    end select
   endif
  end if
  model=calibrated_classifier_cv();model%cv=3;model%ensemble=ensemble==1;model%prefit=prefit==1
  if(method==1)model%method='isotonic'
  if(nfold>0)then
   allocate(model%cv_splits(nfold));model%cv=0
   do fold=1,nfold
    read(u,*)nt,nv;allocate(model%cv_splits(fold)%train(nt),model%cv_splits(fold)%test(nv))
    read(u,*)model%cv_splits(fold)%train;read(u,*)model%cv_splits(fold)%test
   enddo
  endif
  if(storage==0)then
   if(weighted==1)then
    call model%fit(x,y,base,w)
   else
    call model%fit(x,y,base)
   end if
   p=model%predict_proba(q);prediction=model%predict(q);score=model%score(q,truth,qw)
  else
   if(weighted==1)then
    call model%fit(sx,y,base,w)
   else
    call model%fit(sx,y,base)
   end if
   p=model%predict_proba(sq);prediction=model%predict(sq);score=model%score(sq,truth,qw)
  end if
  unchanged=.true.
  if(allocated(before))then
   after=base_response()
   unchanged=all(transfer(before,[0_int64],size(before))==transfer(after,[0_int64],size(after)))
   deallocate(before,after)
  end if
  write(v,*)id,merge(1,0,unchanged),size(model%classes_),size(model%calibrated_classifiers_), &
   size(model%calibrated_classifiers_(1)%calibrators_)
  write(v,*)model%classes_;write(v,*)prediction;write(v,*)p;write(v,*)score
  do fold=1,size(model%calibrated_classifiers_)
   write(v,*)size(model%calibrated_classifiers_(fold)%class_indices_),model%calibrated_classifiers_(fold)%class_indices_
   if(method==0)then
    write(v,*)(model%calibrated_classifiers_(fold)%calibrators_(nt)%a_,nt=1,size(model%calibrated_classifiers_(fold)%calibrators_))
    write(v,*)(model%calibrated_classifiers_(fold)%calibrators_(nt)%b_,nt=1,size(model%calibrated_classifiers_(fold)%calibrators_))
   endif
  enddo
  deallocate(base,x,q,y,truth,w,qw,p,prediction)
  if(allocated(live))deallocate(live)
 end do
 close(u);close(v)
contains
 function stored(a,kind)result(s)
  real(dp),intent(in)::a(:,:)
  integer,intent(in)::kind
  type(csr_matrix)::s,canonical
  integer::i,j,k,nnz
  canonical=csr_from_dense(a)
  if(kind/=2)then
   s=canonical;return
  end if
  ! Reverse column storage, duplicate each value, and retain an explicit zero.
  s%n_rows=canonical%n_rows;s%n_cols=canonical%n_cols
  nnz=2*size(canonical%data)+s%n_rows
  allocate(s%indptr(s%n_rows+1),s%indices(nnz),s%data(nnz));k=1;s%indptr(1)=1
  do i=1,s%n_rows
   do j=canonical%indptr(i+1)-1,canonical%indptr(i),-1
    s%indices(k:k+1)=canonical%indices(j)
    s%data(k)=.25_dp*canonical%data(j);s%data(k+1)=.75_dp*canonical%data(j);k=k+2
   end do
   s%indices(k)=s%n_cols;s%data(k)=0;k=k+1;s%indptr(i+1)=k
  end do
 end function
 subroutine train_base()
  select type(base)
  type is(svc)
   if(storage==0)then
    if(weighted==1)then
     call base%fit(x,y,w)
    else
     call base%fit(x,y)
    end if
   else
    if(weighted==1)then
     call base%fit(sx,y,w)
    else
     call base%fit(sx,y)
    end if
   end if
  type is(nu_svc)
   if(storage==0)then
    if(weighted==1)then
     call base%fit(x,y,w)
    else
     call base%fit(x,y)
    end if
   else
    if(weighted==1)then
     call base%fit(sx,y,w)
    else
     call base%fit(sx,y)
    end if
   end if
  class is(logistic_regression)
   if(storage==0)then
    if(weighted==1)then
     call base%fit(x,y,w)
    else
     call base%fit(x,y)
    end if
   else
    if(weighted==1)then
     call base%fit(sx,y,w)
    else
     call base%fit(sx,y)
    end if
   end if
  class is(multinomial_nb)
   if(storage==0)then
    if(weighted==1)then
     call base%fit(x,y,w)
    else
     call base%fit(x,y)
    end if
   else
    if(weighted==1)then
     call base%fit(sx,y,w)
    else
     call base%fit(sx,y)
    end if
   end if
  type is(kneighbors_classifier)
   if(storage==0)then
    call base%fit(x,y)
   else
    call base%fit(sx,y)
   end if
  class default
   if(storage==0)then
    if(weighted==1)then
     call calibration_base_train(base,x=x,y=y,sample_weight=w)
    else
     call calibration_base_train(base,x=x,y=y)
    endif
   else
    if(weighted==1)then
     call calibration_base_train(base,stored=sx,y=y,sample_weight=w)
    else
     call calibration_base_train(base,stored=sx,y=y)
    endif
   endif
  end select
 end subroutine
 function base_response()result(r)
  real(dp),allocatable::r(:,:)
  select type(base)
  type is(svc)
   if(storage==0)then
    r=base%decision_function(q)
   else
    r=base%decision_function(sq)
   end if
  type is(nu_svc)
   if(storage==0)then
    r=base%decision_function(q)
   else
    r=base%decision_function(sq)
   end if
  class is(logistic_regression)
   if(storage==0)then
    r=base%decision_function(q)
   else
    r=base%decision_function(sq)
   end if
  class is(multinomial_nb)
   if(storage==0)then
    r=base%predict_proba(q)
   else
    r=base%predict_proba(sq)
   end if
  type is(kneighbors_classifier)
   if(storage==0)then
    r=base%predict_proba(q)
   else
    r=base%predict_proba(sq)
   end if
  class default
   if(storage==0)then
    r=calibration_base_response(base,x=q)
   else
    r=calibration_base_response(base,stored=sq)
   endif
  end select
 end function
end program
