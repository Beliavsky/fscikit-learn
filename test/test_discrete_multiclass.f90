program test_discrete_multiclass
  use sklearn_common,only:dp,require
  use sklearn_naive_bayes,only:multinomial_nb,bernoulli_nb,complement_nb
  use sklearn_multiclass,only:one_vs_rest_classifier,one_vs_one_classifier,output_code_classifier
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite
  implicit none
  type(multinomial_nb)::mnb
  type(bernoulli_nb)::bnb
  type(complement_nb)::cnb
  real(dp)::x(18,3),weights(18)
  integer::i,y(18),labels(3),prototype_y(18)
  labels=[-2,5,12]
  do i=1,18
    x(i,:)=[real(mod(i,3)+1,dp)/4,real(mod(i,4)+1,dp)/5,real(mod(i,5)+1,dp)/6]
    y(i)=labels(mod(i,3)+1);prototype_y(i)=mod(i,2);weights(i)=real(mod(i,5),dp)/3
  end do
  mnb%alpha_per_feature=[.2_dp,.4_dp,.7_dp];mnb%class_prior=[.3_dp,.7_dp]
  mnb%fit_prior=.false.;mnb%force_alpha=.false.
  bnb%alpha=.4_dp;bnb%class_prior=[.3_dp,.7_dp];bnb%binarize=.false.
  bnb%fit_prior=.false.;bnb%force_alpha=.false.
  cnb%alpha_per_feature=[.2_dp,.4_dp,.7_dp];cnb%class_prior=[.3_dp,.7_dp];cnb%norm=.true.
  cnb%fit_prior=.false.;cnb%force_alpha=.false.
  call mnb%fit(x,prototype_y,5*weights);call validate(mnb)
  call bnb%fit(x,prototype_y,5*weights);call validate(bnb)
  call cnb%fit(x,prototype_y,5*weights);call validate(cnb)
  print *,'weighted and streaming discrete multiclass: PASS'
contains
  subroutine validate(base)
    class(multinomial_nb),intent(in)::base
    class(multinomial_nb),allocatable::reference
    type(one_vs_rest_classifier)::ovr
    type(one_vs_one_classifier)::ovo
    type(output_code_classifier)::code
    real(dp)::expected(18,3),before(2)
    real(dp),allocatable::prob(:,:),decision(:,:)
    integer::j,binary(18)
    integer,allocatable::prediction(:)
    before=base%class_count_
    call ovr%partial_fit(x(:6,:),y(:6),base,labels,weights(:6))
    call ovr%partial_fit(x(7:,:),y(7:),sample_weight=weights(7:))
    do j=1,3
      binary=merge(1,0,y==labels(j))
      allocate(reference,source=base);call reference%fit(x,binary,weights)
      prob=reference%predict_proba(x);expected(:,j)=prob(:,2)
      select type(head=>ovr%estimators_(j)%estimator_)
      class is(multinomial_nb)
        call require(same_type_as(head,base),'discrete streaming clone dynamic type')
        call require(maxval(abs(head%class_count_-reference%class_count_))<1.e-13_dp, &
          'discrete streaming clone clears prototype class counts')
        call require(maxval(abs(head%feature_count_-reference%feature_count_))<1.e-13_dp, &
          'discrete streaming clone clears prototype feature counts')
        call require(head%force_alpha.eqv.base%force_alpha,'discrete streaming clone alpha policy')
        call require(all(head%class_prior==base%class_prior),'discrete streaming clone fixed priors')
        call require(maxval(abs(head%feature_log_prob_-reference%feature_log_prob_))<1.e-13_dp, &
          'discrete streaming clone retains feature and subclass controls')
      class default
        error stop 'wrong discrete multiclass head'
      end select
      deallocate(reference)
    end do
    do j=1,18
      expected(j,:)=expected(j,:)/sum(expected(j,:))
    end do
    prob=ovr%predict_proba(x)
    call require(maxval(abs(prob-expected))<1.e-13_dp,'discrete OVR probabilities match pooled fits')
    call ovo%partial_fit(x(:6,:),y(:6),base,labels,weights(:6))
    call ovo%partial_fit(x(7:,:),y(7:),sample_weight=weights(7:))
    decision=ovo%decision_function(x);prediction=ovo%predict(x)
    call require(all(shape(decision)==[18,3]).and.all(ieee_is_finite(decision)),'discrete OVO weighted responses')
    code%code_size=2;code%random_state=42;call code%fit(x,y,base,weights);prediction=code%predict(x)
    call require(all(shape(code%code_book_)==[3,6]),'discrete weighted output-code shape')
    call require(all(code%code_book_>=0),'discrete weighted output-code probability words')
    call require(all(base%class_count_==before),'discrete multiclass preserves prototype counts')
  end subroutine
end program
