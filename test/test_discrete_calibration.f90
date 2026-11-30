program test_discrete_calibration
  use sklearn_common,only:dp,require
  use sklearn_calibrated_classifier,only:calibrated_classifier_cv
  use sklearn_naive_bayes,only:categorical_nb,multinomial_nb,bernoulli_nb,complement_nb
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite
  implicit none
  type(calibrated_classifier_cv)::model
  type(categorical_nb)::cat
  type(multinomial_nb)::mnb
  type(bernoulli_nb)::bnb
  type(complement_nb)::cnb
  class(*),allocatable::base
  real(dp)::x(30,3),weights(30),expected(3),prototype_counts(3)
  real(dp),allocatable::prob(:,:)
  integer::y(30),labels(3),i,j,kind,fold
  labels=[-3,2,9]
  do i=1,30
    x(i,:)=[real(mod(i,3),dp)+.3_dp,real(mod(i,4),dp)+.2_dp,real(mod(i,5),dp)+.1_dp]
    y(i)=labels(mod(i,3)+1);weights(i)=real(mod(i,5),dp)/3
  end do
  do j=1,3
    expected(j)=sum(weights,mask=y==labels(j))
  end do
  cat%alpha=.4_dp;cat%min_categories=8;cat%fit_prior=.false.;cat%force_alpha=.false.
  mnb%alpha=.4_dp;bnb%alpha=.4_dp;bnb%binarize_threshold=1.5_dp
  cnb%alpha=.4_dp;cnb%norm=.true.
  do kind=1,4
    select case(kind)
    case(1)
      call cat%fit(x,y,5*weights);allocate(base,source=cat)
    case(2)
      call mnb%fit(x,y,5*weights);allocate(base,source=mnb)
    case(3)
      call bnb%fit(x,y,5*weights);allocate(base,source=bnb)
    case(4)
      call cnb%fit(x,y,5*weights);allocate(base,source=cnb)
    end select
    prototype_counts=counts(base)
    model=calibrated_classifier_cv();model%cv=3;model%method='isotonic';model%ensemble=.false.
    call model%fit(x,y,base,weights)
    call require(maxval(abs(counts(model%calibrated_classifiers_(1)%estimator_)-expected))<1.e-13_dp, &
      'discrete calibration final fit discards prototype counts')
    call probabilities()
    model%ensemble=.true.;call model%fit(x,y,base,weights)
    call require(size(model%calibrated_classifiers_)==3,'discrete calibration ensemble size')
    do fold=1,3
      do j=1,3
        expected(j)=sum(weights,mask=y==labels(j).and.model%fold_id_/=fold)
      end do
      call require(maxval(abs(counts(model%calibrated_classifiers_(fold)%estimator_)-expected))<1.e-13_dp, &
        'discrete calibration fold fit uses only training weights')
    end do
    call probabilities()
    model%prefit=.true.;model%method='sigmoid';call model%fit(x,y,base,weights)
    call require(maxval(abs(counts(model%calibrated_classifiers_(1)%estimator_)-prototype_counts))<1.e-13_dp, &
      'discrete prefit calibration retains fitted counts')
    call probabilities()
    call require(all(counts(base)==prototype_counts),'discrete calibration preserves prototype state')
    deallocate(base)
    do j=1,3
      expected(j)=sum(weights,mask=y==labels(j))
    end do
  end do
  print *,'discrete naive Bayes calibration: PASS'
contains
  function counts(estimator) result(values)
    class(*),intent(in)::estimator
    real(dp),allocatable::values(:)
    select type(estimator)
    type is(categorical_nb)
      values=estimator%class_count_
    class is(multinomial_nb)
      values=estimator%class_count_
    class default
      error stop 'wrong discrete calibration child type'
    end select
  end function
  subroutine probabilities()
    prob=model%predict_proba(x)
    call require(all(shape(prob)==[30,3]),'discrete calibration probability shape')
    call require(all(ieee_is_finite(prob)).and.all(prob>=0).and.all(prob<=1),'discrete calibration probability range')
    call require(maxval(abs(sum(prob,dim=2)-1))<1.e-13_dp,'discrete calibration normalized probabilities')
  end subroutine
end program
