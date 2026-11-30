program test_categorical_multiclass
  use sklearn_common,only:dp,require
  use sklearn_multiclass,only:one_vs_rest_classifier,one_vs_one_classifier,output_code_classifier
  use sklearn_naive_bayes,only:categorical_nb
  implicit none
  type(one_vs_rest_classifier)::ovr
  type(one_vs_one_classifier)::ovo
  type(output_code_classifier)::code
  type(categorical_nb)::base,reference
  real(dp)::x(18,2),weights(18)
  real(dp),allocatable::prob(:,:),expected(:,:),decision(:,:)
  integer::i,j
  integer::y(18),binary(18)
  integer,allocatable::labels(:)
  do i=1,18
    x(i,:)=[real(mod(i,3),dp)+.3_dp,real(mod(i,4),dp)+.7_dp]
    y(i)=mod(i,3)*7-2;weights(i)=real(mod(i,5),dp)/3
  end do
  base%alpha=.4_dp;base%fit_prior=.false.;base%force_alpha=.false.;base%min_categories=6
  base%min_categories_per_feature=[6,7]
  call base%fit(x,mod(y,2))
  call ovr%partial_fit(x(:6,:),y(:6),base,[12,-2,5],weights(:6))
  call ovr%partial_fit(x(7:,:),y(7:),sample_weight=weights(7:))
  allocate(expected(18,3))
  do j=1,3
    binary=merge(1,0,y==ovr%classes_(j))
    reference=base;call reference%fit(x,binary,weights)
    prob=reference%predict_proba(x);expected(:,j)=prob(:,2)
    select type(head=>ovr%estimators_(j)%estimator_)
    type is(categorical_nb)
      call require(maxval(abs(head%class_count_-reference%class_count_))<1.e-13_dp, &
        'categorical OVR cloned streaming counts')
      call require(all(head%n_categories_==[6,7]),'categorical OVR clone retains category controls')
    class default
      error stop 'wrong categorical OVR head'
    end select
  end do
  do i=1,18
    expected(i,:)=expected(i,:)/sum(expected(i,:))
  end do
  prob=ovr%predict_proba(x)
  call require(maxval(abs(prob-expected))<1.e-13_dp,'categorical OVR normalized probabilities')
  call require(sum(base%class_count_)==18,'multiclass fitting preserves prototype')
  call ovo%partial_fit(x(:6,:),y(:6),base,[12,-2,5],weights(:6))
  call ovo%partial_fit(x(7:,:),y(7:),sample_weight=weights(7:))
  decision=ovo%decision_function(x);labels=ovo%predict(x)
  call require(all(shape(decision)==[18,3]).and.size(labels)==18,'categorical OVO responses')
  code%random_state=42;code%code_size=2
  call code%fit(x,y,base,weights);labels=code%predict(x)
  call require(all(shape(code%code_book_)==[3,6]),'categorical output code shape')
  call require(all(code%code_book_>=0),'categorical output code uses probability code words')
  print *,'categorical multiclass: PASS'
end program
