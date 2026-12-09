program test_mixture_pipeline
 use sklearn_common,only:dp,require
 use sklearn_mixture,only:gaussian_mixture,bayesian_gaussian_mixture
 use sklearn_pipeline,only:pipeline
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_decomposition,only:nmf
 use sklearn_function_transformer,only:function_transformer
 use sklearn_frozen,only:frozen_estimator
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 implicit none
 type(pipeline),target::model,outer,converter
 type(gaussian_mixture),target::g
 type(bayesian_gaussian_mixture),target::b
 type(frozen_estimator)::frozen
 type(standard_scaler)::scale
 type(nmf)::reduce
 type(function_transformer)::decode
 type(csr_matrix)::sparse
 real(dp)::x(48,3),ym(48,2)
 real(dp),allocatable::z(:,:),prob(:,:),ll(:),real_labels(:)
 integer,allocatable::labels(:),expected(:),again(:)
 integer::i,kind
 do i=1,48
  x(i,:)=[1.2_dp+sin(real(i,dp)),1.2_dp+cos(.7_dp*i),1.2_dp+sin(.37_dp*i)]+merge(0._dp,3._dp,i<25)
 end do
 ym=1;scale%with_mean=.false.;sparse=csr_from_dense(x)
 do kind=0,1
  g=gaussian_mixture(n_components=2,max_iter=4);b=bayesian_gaussian_mixture(n_components=2,max_iter=4)
  model=pipeline();allocate(model%steps(2));model%steps(1)%name='scale';model%steps(2)%name='density'
  allocate(model%steps(1)%model,source=scale)
  z=scale%fit_transform(x)
  if(kind==0)then
   allocate(model%steps(2)%model,source=g);expected=g%fit_predict(z)
  else
   allocate(model%steps(2)%model,source=b);expected=b%fit_predict(z)
  end if
  labels=model%fit_predict(x)
  call require(all(labels==expected),'mixture Pipeline fit_predict uses fitted prefix features')
  call require(model%bridge_kind()==0.and..not.allocated(model%classes_),'mixture Pipeline remains non-classifier')
  call require(.not.model%can_transform().and..not.model%can_inverse(),'mixture Pipeline is not a transformer')
  prob=model%predict_proba(x);ll=model%score_samples(x);real_labels=model%predict(x)
  call require(all(int(real_labels)==model%predict_class(x)),'real/integer Pipeline component labels')
  call require(all(maxloc(prob,dim=2)-1==model%predict_class(x)),'component posterior prediction')
  call require(abs(sum(ll)/48-model%score(x))<1.e-10_dp,'Pipeline mean likelihood')
  call require(abs(model%score(x,ym)-model%score(x))<1.e-10_dp,'mixture Pipeline ignores matrix scoring targets')
  outer=pipeline();allocate(outer%steps(1));outer%steps(1)%name='inner';allocate(outer%steps(1)%model,source=model)
  again=outer%fit_predict(x,int(ym));call require(all(again==expected),'nested mixture fit_predict ignores matrix targets')
 end do
 ! NMF training codes differ from transform(X); the training labels must use
 ! the fit_transform output, including when the density tail is nested.
 reduce%n_components=2;reduce%init='random';reduce%max_iter=1;reduce%tol=0;reduce%random_state=0
 z=reduce%fit_transform(x);g=gaussian_mixture(n_components=2,max_iter=4);expected=g%fit_predict(z)
 model=pipeline();allocate(model%steps(2));model%steps(1)%name='nmf';model%steps(2)%name='density'
 allocate(model%steps(1)%model,source=reduce);allocate(model%steps(2)%model,source=g)
 outer=pipeline();allocate(outer%steps(1));outer%steps(1)%name='inner';allocate(outer%steps(1)%model,source=model)
 labels=outer%fit_predict(sparse);call require(all(labels==expected),'nested sparse NMF training-code fit_predict')
 decode%validate=.true.;decode%accept_sparse=.true.;decode%func_csr_to_dense=>to_dense
 converter=pipeline();allocate(converter%steps(2));converter%steps(1)%name='dense';converter%steps(2)%name='density'
 allocate(converter%steps(1)%model,source=decode)
 g=gaussian_mixture(n_components=2,max_iter=4);allocate(converter%steps(2)%model,source=g)
 labels=converter%fit_predict(x,spread(1,1,48));again=converter%fit_predict(sparse,ym)
 call require(all(labels==again),'dense/CSR fit_predict with ignored targets')
 call frozen%set_params(converter)
 outer=pipeline();allocate(outer%steps(1));outer%steps(1)%name='frozen';allocate(outer%steps(1)%model,source=frozen)
 call outer%fit(sparse)
 call require(all(outer%predict_class(sparse)==converter%predict_class(sparse)),'frozen densifying Pipeline CSR labels')
 prob=outer%predict_proba(sparse);call require(abs(outer%score(sparse)-converter%score(sparse))<1.e-10_dp,'frozen densifying Pipeline CSR likelihood')
 call require(.not.outer%bridge_supports('fit_predict'),'Frozen tail does not expose fit_predict')
 call g%fit(x);call frozen%set_params(g)
 call require(frozen%is_fitted().and.frozen%bridge_features()==3,'Frozen mixture fitted metadata')
 call require(all(frozen%predict_class(x)==g%predict(x)),'Frozen mixture labels')
 outer=pipeline();allocate(outer%steps(1));outer%steps(1)%name='frozen';allocate(outer%steps(1)%model,source=frozen)
 call outer%fit(sparse);call require(abs(outer%score(x)-g%score(x))<1.e-10_dp,'frozen mixture CSR fit is a no-op')
 print '(a)','mixture Pipeline native passed'
contains
 function to_dense(input)result(output)
  type(csr_matrix),intent(in)::input
  real(dp),allocatable::output(:,:)
  output=input%to_dense()
 end function
end program
