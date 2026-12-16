program test_dictionary_random_state
  use sklearn_common,only:dp,require
  use sklearn_dictionary,only:dictionary_learning,sparse_pca,dict_learning,dictionary_learning_result
  use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  type(dictionary_learning)::model
  type(sparse_pca)::pca
  type(dictionary_learning_result)::f
  type(legacy_random_state)::r,s
  real(dp)::x(5,3),a,b,cache
  real(dp),allocatable::code(:,:)
  character(20)::mode
  call get_command_argument(1,mode)
  x=0;model%n_components=4;model%max_iter=2;model%fit_algorithm='cd';model%random_state=-1
  call seed_legacy_uint32(r,4294967295_int64);cache=r%normal();s=r
  if(mode=='negative_seed')then
    call model%fit(x)
    error stop 'negative integer seed accepted'
  end if
  code=model%fit_transform(x,random_state=r)
  f=dict_learning(x,4,1._dp,max_iter=2,method='cd',random_state=s)
  call require(maxval(abs(model%components_-f%dictionary))==0,'function and estimator shared streams agree')
  a=r%normal();b=s%normal();call require(a==b,'function and estimator Gaussian cache agrees')
  s=r;model%max_iter=0;call model%fit(x,random_state=r)
  a=r%uniform();b=s%uniform();call require(a==b,'zero iterations consume no draws')
  pca%n_components=4;pca%max_iter=2;pca%method='cd';pca%random_state=-1
  call pca%fit(x,random_state=r);s=r;code=pca%transform(x)
  a=r%normal();b=s%normal();call require(a==b,'SparsePCA transform consumes no draws')
  print *,'DictionaryLearning and SparsePCA shared streams: PASS'
end program
