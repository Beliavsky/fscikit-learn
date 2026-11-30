program test_mlp_selector
 use sklearn,only:dp,mlp_classifier,mlp_regressor,select_from_model
 use sklearn_naive_bayes,only:gaussian_nb
 use sklearn_common,only:require
 implicit none
 type(gaussian_nb)::bayes
 type(select_from_model)::bayes_selector
 type(mlp_classifier)::classifier,equivalent
 type(mlp_regressor)::regressor
 type(select_from_model)::selector,reg_selector
 real(dp)::x(36,5),yr(36,3)
 integer::yi(36,3),i,j,cap_calls=0
 real(dp),allocatable::saved(:,:),selected(:,:)
 do i=1,36
  do j=1,5;x(i,j)=sin(real(i*j,dp));end do
  yi(i,:)=[mod(i,2),mod(i/2,2),mod(i/3,2)]
 end do
 yr(:,1)=x(:,1)+x(:,2);yr(:,2)=x(:,3)-x(:,4);yr(:,3)=x(:,1)-x(:,5)
 classifier%hidden_layer_sizes=[4];classifier%solver='sgd';classifier%random_state=42
 classifier%max_iter=4;classifier%shuffle=.false.;classifier%warm_start=.true.
 call classifier%fit(x,yi);saved=classifier%predict_proba(x)
 selector%importance_getter='callback';selector%importance_func=>importance
 selector%max_features_func=>cap
 allocate(selector%estimator,source=classifier)
 do i=1,3
  call selector%partial_fit(x((i-1)*12+1:i*12,:),yi((i-1)*12+1:i*12,:),classes=[0,1,2])
 end do
 call require(cap_calls==1,'selector partial_fit computes the feature cap only on the first call')
 select type(child=>selector%estimator_)
 type is(mlp_classifier)
  call require(child%t_==36,'selector streaming starts from constructor state and retains optimizer history')
  call require(child%n_outputs_==3,'selector streaming retains joint multilabel training')
 class default;call require(.false.,'selector MLP child type')
 end select
 call require(all(saved==classifier%predict_proba(x)),'selector does not mutate fitted caller prototype')
 call selector%fit(x,real(yi,dp))
 select type(child=>selector%estimator_)
 type is(mlp_classifier)
  call require(child%t_==144,'full selector refit resets streaming history')
 end select
 selector%prefit=.true.;call selector%partial_fit(x,yi,classes=[100,101])
 select type(child=>selector%estimator_)
 type is(mlp_classifier)
  call require(child%t_==144,'prefit partial_fit ignores forwarded class declarations')
 end select
 regressor%hidden_layer_sizes=[4];regressor%solver='sgd';regressor%random_state=42
 regressor%max_iter=4;regressor%shuffle=.false.;regressor%warm_start=.true.
 reg_selector%importance_getter='callback';reg_selector%importance_func=>importance
 allocate(reg_selector%estimator,source=regressor)
 selected=reg_selector%fit_transform(x,yr)
 select type(child=>reg_selector%estimator_)
 type is(mlp_regressor)
  call require(child%n_outputs_==3,'selector matrix fit retains one joint MLP regressor')
  call require(child%t_==144,'joint selector full fit records all epochs')
 end select
 call reg_selector%partial_fit(x,yr)
 select type(child=>reg_selector%estimator_)
 type is(mlp_regressor)
  call require(child%t_==180,'fit followed by partial_fit continues the fitted optimizer')
 end select
 call require(size(selected,1)==36,'selector fit_transform preserves sample count')
 equivalent=classifier
 call classifier%fit(x,3*yi+2);call equivalent%fit(x,1+0*yi)
 call require(all(classifier%predict_proba(x)==equivalent%predict_proba(x)), &
  'two nonzero indicator values train as boolean positives')
 call require(classifier%score(x,3*yi+2)==0,'nonstandard indicator score compares original target entries')
 call bayes%fit(x,yi(:,1))
 allocate(bayes_selector%estimator,source=bayes)
 call bayes_selector%partial_fit(x(:12,:),real(yi(:12,1),dp),classes=[0,1])
 select type(child=>bayes_selector%estimator_)
 type is(gaussian_nb)
  call require(sum(child%class_count_)==12,'selector first GaussianNB partial fit discards fitted prototype counts')
 end select
 call bayes_selector%partial_fit(x(13:24,:),yi(13:24,1:1),classes=[0,1])
 select type(child=>bayes_selector%estimator_)
 type is(gaussian_nb)
  call require(sum(child%class_count_)==24,'selector GaussianNB streaming retains prior chunk counts')
 end select
 print *,'MLP selector matrix and incremental lifecycle tests passed'
contains
 subroutine importance(model,values,matrix)
  class(*),intent(in)::model
  real(dp),allocatable,intent(out)::values(:,:)
  logical,intent(out)::matrix
  matrix=.true.
  select type(model)
  type is(mlp_classifier);values=transpose(model%layers_(1)%weights)
  type is(mlp_regressor);values=transpose(model%layers_(1)%weights)
  end select
 end subroutine
 integer function cap(data)result(n)
  real(dp),intent(in)::data(:,:)
  cap_calls=cap_calls+1;n=size(data,2)/2
 end function
end program
