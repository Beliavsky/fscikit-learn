program test_incremental_selector
 use sklearn,only:dp,select_from_model,perceptron,passive_aggressive_classifier,passive_aggressive_regressor
 use sklearn_naive_bayes,only:multinomial_nb,bernoulli_nb,complement_nb
 use sklearn_common,only:require
 implicit none
 type(multinomial_nb)::mnb
 type(bernoulli_nb)::bnb
 type(complement_nb)::cnb
 type(perceptron)::perc
 type(passive_aggressive_classifier)::pac
 type(passive_aggressive_regressor)::par
 type(select_from_model)::model
 real(dp)::x(36,3),y(36),alpha(3)=[.2_dp,.4_dp,.8_dp]
 integer::labels(36),i,kind
 do i=1,36
  x(i,:)=[real(mod(i,5),dp)/5,real(mod(i,7),dp)/7,real(mod(i,11),dp)/11]
  labels(i)=mod(i,2);y(i)=x(i,1)-x(i,2)+.4_dp*x(i,3)
 end do
 mnb%alpha_per_feature=alpha;mnb%force_alpha=.false.;mnb%fit_prior=.false.;mnb%class_prior=[.3_dp,.7_dp]
 bnb%alpha=.4_dp;bnb%binarize=.false.;bnb%binarize_threshold=.35_dp
 cnb%alpha_per_feature=alpha;cnb%norm=.true.
 call mnb%fit(x,labels);call bnb%fit(x,labels);call cnb%fit(x,labels)
 do kind=0,2
  model=select_from_model();model%importance_getter='callback';model%importance_func=>importance
  select case(kind)
  case(0);allocate(model%estimator,source=mnb)
  case(1);allocate(model%estimator,source=bnb)
  case(2);allocate(model%estimator,source=cnb)
  end select
  call model%partial_fit(x(:12,:),real(labels(:12),dp),classes=[0,1])
  select type(child=>model%estimator_)
  class is(multinomial_nb)
   call require(sum(child%class_count_)==12,'discrete NB first selector chunk excludes trained prototype counts')
   if(kind/=1)call require(all(child%alpha_per_feature==alpha),'discrete NB clone retains per-feature smoothing')
  end select
  call model%partial_fit(x(13:24,:),reshape(labels(13:24),[12,1]),classes=[0,1])
  select type(child=>model%estimator_)
  class is(multinomial_nb)
   call require(sum(child%class_count_)==24,'discrete NB selector retains prior chunk counts')
   select type(child)
   type is(multinomial_nb)
    call require(.not.child%force_alpha.and..not.child%fit_prior,'NB clone retains prior and smoothing controls')
    call require(all(child%class_prior==[.3_dp,.7_dp]),'NB clone retains explicit prior')
   type is(bernoulli_nb)
    call require(.not.child%binarize.and.child%binarize_threshold==.35_dp,'Bernoulli clone retains binarization controls')
   type is(complement_nb)
    call require(child%norm,'Complement clone retains normalization control')
   end select
  end select
 end do
 call require(sum(mnb%class_count_)==36.and.sum(bnb%class_count_)==36.and.sum(cnb%class_count_)==36, &
  'selector updates preserve caller NB prototypes')
 perc%max_iter=4;perc%tol=-1;perc%shuffle=.false.;perc%warm_start=.true.;perc%random_state=42
 perc%penalty='l1';call perc%fit(x,labels)
 pac%max_iter=4;pac%tol=-1;pac%shuffle=.false.;pac%warm_start=.true.;pac%random_state=42
 pac%average=3;call pac%fit(x,labels)
 par%max_iter=4;par%tol=-1;par%shuffle=.false.;par%warm_start=.true.;par%random_state=42
 par%average=3;call par%fit(x,y)
 do kind=3,5
  model=select_from_model()
  select case(kind)
  case(3);allocate(model%estimator,source=perc)
  case(4);allocate(model%estimator,source=pac)
  case(5);allocate(model%estimator,source=par)
  end select
  if(kind<5)then
   call model%partial_fit(x(:12,:),labels(:12),classes=[0,1])
   call model%partial_fit(x(13:24,:),real(labels(13:24),dp),classes=[0,1])
  else
   call model%partial_fit(x(:12,:),y(:12))
   call model%partial_fit(x(13:24,:),reshape(y(13:24),[12,1]))
  end if
  select type(child=>model%estimator_)
  type is(perceptron)
   call require(child%t_==25,'Perceptron selector starts cold then retains update history')
   call require(model%threshold_value()==1.e-5_dp,'L1 Perceptron selector uses source default threshold')
  type is(passive_aggressive_classifier)
   call require(child%t_==25.and.child%average==3,'PA classifier selector retains constructor and optimizer history')
  type is(passive_aggressive_regressor)
   call require(child%t_==25.and.child%average==3,'PA regressor selector retains constructor and optimizer history')
  end select
 end do
 call require(perc%t_==145.and.pac%t_==145.and.par%t_==145,'linear selector updates preserve fitted caller prototypes')
 perc%class_weight_balanced=.true.;model=select_from_model()
 allocate(model%estimator,source=perc);call model%fit(x,labels)
 call model%partial_fit(x(:12,:),labels(:12),classes=[0,1])
 select type(child=>model%estimator_)
 type is(perceptron)
  call require(child%t_==157,'balanced Perceptron partial updates are available after full fit')
 end select
 print *,'incremental selector clone and history tests passed'
contains
 subroutine importance(base,values,matrix)
  class(*),intent(in)::base
  real(dp),allocatable,intent(out)::values(:,:)
  logical,intent(out)::matrix
  matrix=.true.
  select type(base)
  class is(multinomial_nb);values=base%feature_log_prob_
  end select
 end subroutine
end program
