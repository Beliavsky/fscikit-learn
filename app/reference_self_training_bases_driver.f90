program reference_self_training_bases_driver
 use sklearn_common,only:dp
 use sklearn_self_training,only:self_training_classifier
 use sklearn_naive_bayes,only:multinomial_nb,bernoulli_nb,complement_nb,gaussian_nb
 use sklearn_neural_network,only:mlp_classifier
 use sklearn_sgd,only:sgd_classifier
 use sklearn_tree,only:decision_tree_classifier,extra_tree_classifier
 use sklearn_dummy,only:dummy_classifier
 use sklearn_hist_gradient_boosting,only:hist_gradient_boosting_classifier
 use sklearn_classic_gradient_boosting,only:gradient_boosting_classifier
 use sklearn_adaboost,only:adaboost_classifier
 use sklearn_linear_model,only:perceptron,passive_aggressive_classifier,ridge_classifier,logistic_regression
 use sklearn_svm,only:svc,linear_svc
 use sklearn_neighbors,only:kneighbors_classifier
 use sklearn_base_dispatch,only:train_classifier,base_fitted,predict_labels=>labels,base_proba,base_decision
 use,intrinsic::iso_fortran_env,only:int64
 implicit none
 type(self_training_classifier)::model
 type(multinomial_nb)::mnb
 type(bernoulli_nb)::bnb
 type(complement_nb)::cnb
 type(gaussian_nb)::gnb
 type(mlp_classifier)::mlp
 type(sgd_classifier)::sgd
 type(decision_tree_classifier)::tree
 type(extra_tree_classifier)::extra
 type(dummy_classifier)::dummy
 type(hist_gradient_boosting_classifier)::hist
 type(gradient_boosting_classifier)::gb
 type(adaboost_classifier)::ada
 type(perceptron)::perc
 type(passive_aggressive_classifier)::pa
 type(ridge_classifier)::ridge
 type(linear_svc)::linear
 type(svc)::svm
 type(logistic_regression)::lr
 type(kneighbors_classifier)::knn
 class(*),allocatable::prototype
 real(dp),allocatable::x(:,:),query(:,:),row(:)
 integer,allocatable::y(:),ids(:),train(:)
 integer::task,warm,criterion,response,n,p,i,reason
 interface emit
  procedure emit_r1,emit_r2,emit_i1,emit_r0
 end interface
 read(*,*)task,warm,criterion,response,model%max_iter,model%k_best,n,p
 call bits(row,1);model%threshold=row(1)
 allocate(x(n,p),query(7,p),y(n));read(*,*)y
 do i=1,n;call bits(row,p);x(i,:)=row;end do
 do i=1,7;call bits(row,p);query(i,:)=row;end do
 if(criterion==1)model%criterion='k_best'
 if(criterion==2)model%criterion='unknown'
 mnb%alpha=.4_dp;bnb%alpha=.4_dp;cnb%alpha=.4_dp;bnb%binarize_threshold=.35_dp;cnb%norm=.true.
 mlp%hidden_layer_sizes=[3];mlp%activation='tanh';mlp%solver='sgd';mlp%max_iter=3;mlp%batch_size=7
 mlp%random_state=42;mlp%shuffle=.false.;mlp%warm_start=warm/=0;mlp%alpha=.01_dp
 mlp%learning_rate_init=.02_dp;mlp%momentum=.4_dp;mlp%tol=1.e-8_dp;mlp%n_iter_no_change=100
 sgd%max_iter=3;sgd%tol=-1;sgd%shuffle=.false.;sgd%warm_start=warm/=0;sgd%random_state=42
 sgd%learning_rate='constant';sgd%eta0=.1_dp;sgd%alpha=.01_dp;sgd%loss='log_loss'
 if(task==5)sgd%loss='modified_huber'
 if(task==20)sgd%loss='hinge'
 tree%max_depth=2;tree%min_samples_leaf=2;tree%random_state=42
 extra%max_depth=2;extra%min_samples_leaf=2;extra%random_state=42
 hist%max_iter=3;hist%max_leaf_nodes=5;hist%min_samples_leaf=2;hist%random_state=42;hist%warm_start=warm/=0
 gb%n_estimators=3;gb%max_depth=2;gb%random_state=42;gb%warm_start=warm/=0
 ada%n_estimators=3;ada%learning_rate=.4_dp;ada%random_state=42
 perc%max_iter=3;perc%tol=-1;perc%shuffle=.false.;perc%warm_start=warm/=0;perc%random_state=42
 pa%max_iter=3;pa%tol=-1;pa%shuffle=.false.;pa%warm_start=warm/=0;pa%random_state=42
 linear%dual='false';linear%tol=1.e-8_dp;linear%random_state=42
 svm%tol=1.e-4_dp
 lr%c=.8_dp;lr%tol=1.e-10_dp;lr%max_iter=500
 knn%n_neighbors=3
 select case(task)
 case(0);allocate(prototype,source=mnb)
 case(1);allocate(prototype,source=bnb)
 case(2);allocate(prototype,source=cnb)
 case(3);allocate(prototype,source=mlp)
 case(4,5,20);allocate(prototype,source=sgd)
 case(6);allocate(prototype,source=tree)
 case(7);allocate(prototype,source=extra)
 case(8);allocate(prototype,source=dummy)
 case(9);allocate(prototype,source=hist)
 case(10);allocate(prototype,source=gb)
 case(11);allocate(prototype,source=ada)
 case(12);allocate(prototype,source=perc)
 case(13);allocate(prototype,source=pa)
 case(14);allocate(prototype,source=ridge)
 case(15);allocate(prototype,source=linear)
 case(16);allocate(prototype,source=svm)
 case(17);allocate(prototype,source=lr)
 case(18);allocate(prototype,source=gnb)
 case(19);allocate(prototype,source=knn)
 end select
 ids=[(i,i=1,n)];train=pack(ids,y/=-1)
 if(warm/=0)call train_classifier(prototype,x(train,:),y(train))
 call model%fit(x,y,prototype)
 reason=1
 if(model%termination_condition_=='max_iter')reason=2
 if(model%termination_condition_=='all_labeled')reason=3
 call emit([model%n_iter_,reason,model%n_features_in_]);call emit(model%classes_)
 call emit(model%transduction_);call emit(model%labeled_iter_);call emit(model%predict(query))
 call emit(model%score(query,spread(model%classes_(1),1,7)))
 if(response==1.or.(response==4.and.base_proba(prototype)))call emit(model%predict_proba(query))
 if(response==2.or.(response==4.and.has_log(prototype))) &
  call emit(model%predict_log_proba(query))
 if(response==3.or.(response==4.and.base_decision(prototype))) &
  call emit(model%decision_function(query))
 call state(model%estimator_)
 call emit([merge(1,0,base_fitted(prototype))])
 if(warm/=0)then
  call emit(predict_labels(prototype,query));call state(prototype)
 end if
 call emit(y);call emit(x)
contains
 logical function has_log(base)result(available)
  class(*),intent(in)::base
  available=base_proba(base)
  select type(base)
  type is(hist_gradient_boosting_classifier);available=.false.
  type is(kneighbors_classifier);available=.false.
  end select
 end function
 subroutine state(base)
  class(*),intent(in)::base
  select type(base)
  type is(mlp_classifier)
   call emit([base%n_iter_,int(base%t_)]);if(allocated(base%loss_curve_))call emit(base%loss_curve_)
  type is(sgd_classifier)
   call emit([real(base%n_iter_,dp),base%t_]);call emit(base%coef_);call emit(base%intercept_)
  type is(hist_gradient_boosting_classifier)
   call emit([base%n_iter_])
  type is(gradient_boosting_classifier)
   call emit([base%n_estimators_])
  end select
 end subroutine
 subroutine bits(values,n)
  real(dp),allocatable,intent(out)::values(:)
  integer,intent(in)::n
  integer(int64)::raw(n)
  read(*,*)raw;values=transfer(raw,[0._dp],n)
 end subroutine
 subroutine emit_r1(values)
  real(dp),intent(in)::values(:)
  write(*,*)values
 end subroutine
 subroutine emit_r2(values)
  real(dp),intent(in)::values(:,:)
  write(*,*)values
 end subroutine
 subroutine emit_i1(values)
  integer,intent(in)::values(:)
  write(*,*)values
 end subroutine
 subroutine emit_r0(value)
  real(dp),intent(in)::value
  write(*,*)value
 end subroutine
end program
